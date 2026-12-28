"""Differentiable G1 dynamics for short-horizon world-model policy updates.

State71 = root position3, WXYZ4, world link-origin linear/angular velocity6,
teacher-order joint positions29 and velocities29. Context carries measured
physics parameters; history contains issued, clipped normalized actions so a
caller can represent actuator delay. No simulator or teacher is imported.

The training/collection adapter must supply sufficient context for its domain
randomization and terrain. context_dim=0 describes known fixed physics only;
this module does not silently disable the simulator's randomization.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from holomotion.src.models.world_model.config import WorldModelConfig

from holomotion.src.models.world_model import heading_so3_dynamics as reference
from holomotion.src.models.world_model import gencoord_dynamics as official


from holomotion.src.core.math.quaternion_wxyz import quat_multiply
from holomotion.src.core.math.quaternion_wxyz import quat_conjugate
from holomotion.src.core.math.quaternion_wxyz import unit_quaternion
from holomotion.src.core.math.quaternion_wxyz import quat_rotate
from holomotion.src.core.math.quaternion_wxyz import quat_exp
from holomotion.src.core.math.quaternion_wxyz import quat_log


class DifferentiableWorldModel(nn.Module):
    """Predict one policy-step residual in the current root frame.

    Translation/yaw equivariance is explicit. Canonical features omit world XY
    and yaw. A rough-terrain adapter therefore must include terrain information
    in its context rather than treating arbitrary terrain as a flat surface.
    """

    state_dim = 71
    residual_dim = 70
    feature_dim = 68

    def __init__(self, config=None):
        super().__init__()
        self.config = config or WorldModelConfig()
        c = self.config
        self.residual_dim = (
            35 if c.prediction_mode == "official_gencoord" else 70
        )
        self.feature_dim = 71 if c.reference_semantics else 68
        width = self.feature_dim + c.num_actions + c.context_dim
        if not c.reference_semantics:
            width += c.num_actions * c.action_history_steps
        if c.collection_dynamics_adaptation:
            self.register_buffer("actuation_default", torch.zeros(29))
            self.register_buffer("actuation_scale", torch.ones(29))
            self.actuation_configured = False
        self.register_buffer("input_mean", torch.zeros(width))
        self.register_buffer("input_scale", torch.ones(width))
        self.register_buffer("delta_mean", torch.zeros(self.residual_dim))
        self.register_buffer("delta_scale", torch.ones(self.residual_dim))
        self.register_buffer(
            "normalizer_count", torch.zeros((), dtype=torch.float64)
        )
        if c.reference_semantics:
            self.register_buffer("input_var", torch.ones(width))
            self.register_buffer("delta_var", torch.ones(self.residual_dim))
            self.input_scale.fill_(math.sqrt(1 + 0.01**2))
            if c.prediction_mode != "official_gencoord":
                self.delta_scale.fill_(math.sqrt(1 + 1e-4**2))
        layers = []
        for hidden in c.hidden_dims:
            layers.append(nn.Linear(width, hidden))
            if c.reference_semantics:
                layers.append(nn.LayerNorm(hidden))
            layers.append(nn.SiLU())
            width = hidden
        layers.append(nn.Linear(width, self.residual_dim))
        self.dynamics = nn.Sequential(*layers)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)
        # Separate head keeps the State71 dynamics API and disabled numerical
        # path unchanged. It shares the frozen input normalizer, not parameters.
        self.contact_head = None
        if c.contact_prediction_enabled and c.contact_body_names:
            contact_width = self.input_mean.numel()
            contact_layers = []
            for hidden in c.contact_hidden_dims:
                contact_layers.extend(
                    (nn.Linear(contact_width, hidden), nn.SiLU())
                )
                contact_width = hidden
            contact_layers.append(
                nn.Linear(contact_width, len(c.contact_body_names))
            )
            self.contact_head = nn.Sequential(*contact_layers)
            self.register_buffer(
                "contact_prior", torch.full((len(c.contact_body_names),), 0.5)
            )
            self.register_buffer(
                "contact_prior_count", torch.zeros((), dtype=torch.float64)
            )

    @staticmethod
    def replay_state(qpos, qvel):
        """Convert collector replay coordinates; angular qvel is root-local."""
        if qpos.shape[-1] != 36 or qvel.shape[-1] != 35:
            raise ValueError(
                "Expected free-root WXYZ plus teacher-order 29 joints"
            )
        return torch.cat(
            (
                qpos[..., :7],
                qvel[..., :3],
                quat_rotate(qpos[..., 3:7], qvel[..., 3:6]),
                qpos[..., 7:],
                qvel[..., 6:],
            ),
            -1,
        )

    @staticmethod
    def canonical(state):
        if state.shape[-1] != 71:
            raise ValueError(
                "Expected State71 in the documented joint/frame order"
            )
        quat = unit_quaternion(state[..., 3:7])
        inverse = quat_conjugate(quat)
        gravity = torch.zeros_like(state[..., :3])
        gravity[..., 2] = -1
        return torch.cat(
            (
                state[..., 2:3],
                quat_rotate(inverse, gravity),
                quat_rotate(inverse, state[..., 7:10]),
                quat_rotate(inverse, state[..., 10:13]),
                state[..., 13:],
            ),
            -1,
        )

    @staticmethod
    def difference(state, next_state):
        """Body-frame position/rotation/twist changes, then joint changes."""
        quat = unit_quaternion(state[..., 3:7])
        inverse = quat_conjugate(quat)
        return torch.cat(
            (
                quat_rotate(inverse, next_state[..., :3] - state[..., :3]),
                quat_log(quat_multiply(inverse, next_state[..., 3:7])),
                quat_rotate(inverse, next_state[..., 7:10] - state[..., 7:10]),
                quat_rotate(
                    inverse, next_state[..., 10:13] - state[..., 10:13]
                ),
                next_state[..., 13:] - state[..., 13:],
            ),
            -1,
        )

    @staticmethod
    def integrate(state, delta):
        quat = unit_quaternion(state[..., 3:7])
        return torch.cat(
            (
                state[..., :3] + quat_rotate(quat, delta[..., :3]),
                unit_quaternion(
                    quat_multiply(quat, quat_exp(delta[..., 3:6]))
                ),
                state[..., 7:10] + quat_rotate(quat, delta[..., 6:9]),
                state[..., 10:13] + quat_rotate(quat, delta[..., 9:12]),
                state[..., 13:] + delta[..., 12:],
            ),
            -1,
        )

    def configure_collection_actuation(self, nominal_default, action_scale):
        if not self.config.collection_dynamics_adaptation:
            raise ValueError("Explicit collection dynamics model required")
        with torch.no_grad():
            self.actuation_default.copy_(
                torch.as_tensor(nominal_default)
                .to(self.actuation_default)
                .reshape(29)
            )
            self.actuation_scale.copy_(
                torch.as_tensor(action_scale)
                .to(self.actuation_scale)
                .reshape(-1)
                .expand(29)
            )
        self.actuation_configured = True

    def advance_context(self, context, action):
        if not self.config.collection_dynamics_adaptation:
            return context
        if not self.actuation_configured:
            raise RuntimeError(
                "Measured nominal actuation must be bound before imagination"
            )
        from holomotion.src.models.world_model.context import advance_collection_context

        return advance_collection_context(
            context, action, self.actuation_default, self.actuation_scale
        )

    def features(self, state, action, history, context=None):
        leading = state.shape[:-1]
        c = self.config
        if action.shape != (*leading, c.num_actions):
            raise ValueError(
                "Actions must match the state batch and 29-joint order"
            )
        if history.shape != (*leading, c.action_history_steps, c.num_actions):
            raise ValueError("Missing or incompatible issued-action history")
        values = (
            (
                reference.invariant_features(
                    state,
                    elementwise=getattr(self, "_rotation_elementwise", False),
                ),
                action,
            )
            if c.reference_semantics
            else (self.canonical(state), action, history.flatten(-2))
        )
        if c.context_dim:
            if context is None or context.shape != (*leading, c.context_dim):
                raise ValueError(
                    "Measured physics context is required by this model"
                )
            if c.collection_dynamics_adaptation:
                from holomotion.src.models.world_model.context import normalize_collection_context

                context = normalize_collection_context(context)
            elif c.reference_semantics:
                context = reference.normalize_physics_context(context)
            values += (context,)
        elif context is not None and context.shape != (*leading, 0):
            raise ValueError(
                "Configure context_dim before supplying physics context"
            )
        return torch.cat(values, -1)

    def forward(self, state, action, history, context=None):
        features = (
            self.features(state, action, history, context) - self.input_mean
        ) / self.input_scale
        prediction = self.dynamics(features)
        if self.config.prediction_mode == "official_gencoord":
            return official.integrate(
                state,
                prediction,
                dt=1 / self.config.policy_hz,
                decimation=self.config.simulation_decimation,
            )
        delta = prediction * self.delta_scale + self.delta_mean
        return (
            reference.integrate(
                state,
                delta,
                elementwise=getattr(self, "_rotation_elementwise", False),
            )
            if self.config.reference_semantics
            else self.integrate(state, delta)
        )

    def contact_logits(self, state, action, history, context=None):
        """Per-body contact during the 20 ms window following this action.

        Targets use the native sensor history at the end of that window,
        including its configured history length and unchanged force threshold. Binary labels,
        body order and threshold receipt are collector responsibilities.
        Sigmoid probabilities sum to the expected native contact-body count;
        no class weighting or probability threshold is used in Actor reward.
        """
        if self.contact_head is None:
            raise ValueError(
                "Contact head is disabled; configure exact contact_body_names"
            )
        features = (
            self.features(state, action, history, context) - self.input_mean
        ) / self.input_scale
        return self.contact_head(features)

    @staticmethod
    def advance_history(history, action):
        if history.shape[-2] == 0:
            return history
        return torch.cat((history[..., 1:, :], action.unsqueeze(-2)), -2)
