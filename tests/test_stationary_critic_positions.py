"""CPU analytic consumer checks; native CUDA/update qualification remains separate."""
import ast
import inspect
import os
from pathlib import Path
import unittest
import jax
import jax.numpy as jnp
import numpy as np
import mujoco
import torch
from holomotion.src.algo.supermimic import jax_task as t
from holomotion.src.env.reference_tracking.kinematics import G1Kinematics


class PositionOnlyConsumer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_path=os.environ.get('STATIONARY_CPU_MODEL')
        if not model_path:
            raise unittest.SkipTest('Set STATIONARY_CPU_MODEL to the real native G1 XML')
        k=G1Kinematics('cpu',mujoco.MjModel.from_xml_path(model_path))
        cls.kin={name:getattr(k,name) for name in ('parent','joint_idx','tracked_idx')}
        cls.kin.update({name:jnp.asarray(np.asarray(getattr(k,name))) for name in ('axes','off_p','off_R')})
        rng=np.random.default_rng(137)
        rand=lambda shape:jnp.asarray(rng.standard_normal(shape,dtype=np.float32)*.2)
        def quat(shape):
            value=rand(shape+(4,))
            return t.quat_to_mat(value/jnp.linalg.norm(value,axis=-1,keepdims=True))
        cls.frames=jnp.asarray([[0,5,69],[2,33,70]],jnp.int32)
        cls.state=(rand((2,3,3)),quat((2,3)),rand((2,3,3)),rand((2,3,3)),rand((2,3,29)),rand((2,3,29)))
        cls.xi=rand((2,3,35))
        cls.full=dict(root_p=rand((71,3)),root_R=quat((71,)),body_p=rand((71,14,3)),body_R=quat((71,14)),q=rand((71,29)),qd=rand((71,29)),root_v_local=rand((71,3)),root_w_local=rand((71,3)),clip_id=jnp.zeros(71,jnp.int32),clip_end=jnp.asarray([70],jnp.int32),goal_stride=5)
        cls.slim={name:value for name,value in cls.full.items() if name!='body_R'}

    def test_original_position_expression_ast_preserved(self):
        full=ast.parse(inspect.getsource(t.anchored_reference)).body[0]
        pos=ast.parse(inspect.getsource(t.anchored_reference_positions)).body[0]
        self.assertEqual([ast.dump(x,include_attributes=False) for x in full.body[:-2]],
                         [ast.dump(x,include_attributes=False) for x in pos.body[1:-1]])

    def test_actual_critic_feature_jit_uses_nine_fields_without_rotation(self):
        native=jax.jit(lambda state:t.critic_features(self.kin,self.full,state,self.frames,self.xi))
        compact=jax.jit(lambda state:t.critic_features(self.kin,self.slim,state,self.frames,self.xi,positions_only=True))
        a,b=native(self.state),compact(self.state)
        self.assertEqual(np.asarray(a).tobytes(),np.asarray(b).tobytes())
        self.assertTrue(np.isfinite(np.asarray(b)).all())
        # Reproduce the old consumer failure with the same nine-field schema.
        with self.assertRaises(KeyError):
            jax.make_jaxpr(lambda state:t.critic_features(self.kin,self.slim,state,self.frames,self.xi))(self.state)

    def test_position_consumer_gradients_match_native_expression(self):
        native=jax.jit(jax.grad(lambda state:t.critic_features(self.kin,self.full,state,self.frames,self.xi).sum()))
        compact=jax.jit(jax.grad(lambda state:t.critic_features(self.kin,self.slim,state,self.frames,self.xi,positions_only=True).sum()))
        for a,b in zip(native(self.state),compact(self.state),strict=True):
            self.assertEqual(np.asarray(a).tobytes(),np.asarray(b).tobytes())
            self.assertTrue(np.isfinite(np.asarray(b)).all())
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
