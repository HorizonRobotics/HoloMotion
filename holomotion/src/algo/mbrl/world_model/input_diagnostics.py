"""Passive diagnostics for real and imagined world-model inputs."""

import torch


class WorldModelInputDiagnostics:
    """Passive, removable imagination-input observer; no parameters or RNG.

    Accumulators stay on the model device. report() is the only host transfer
    during imagination. Never included in model state_dict/config/checkpoints.
    """

    def __init__(self, model):
        self.model = model
        self.width = model.input_mean.numel()
        self.stats = model.input_mean.new_zeros(
            self.width + 29 + 3, dtype=torch.float64
        )
        self.handle = None

    def layout(self):
        c = self.model.config
        if c.reference_semantics:
            blocks = [
                dict(name="heading_invariant_state", offset=0, size=71),
                dict(name="current_issued_action", offset=71, size=29),
                dict(
                    name="normalized_measured_physics_context",
                    offset=100,
                    size=c.context_dim,
                ),
            ]
            return dict(
                input_width=self.width,
                input_blocks=blocks,
                canonical_state_blocks=[],
                issued_action_history_steps=[],
                history_order="policy history retained but not a WM input",
                residual_width=self.model.residual_dim,
                residual_blocks=[],
                representation=(
                    "official GenCoord velocity increments; existing reference inputs"
                    if c.prediction_mode == "official_gencoord"
                    else "reference heading/SO3"
                ),
            )
        blocks = [
            dict(name="canonical_state", offset=0, size=68),
            dict(name="current_issued_action", offset=68, size=29),
            dict(
                name="issued_action_history",
                offset=97,
                size=29 * c.action_history_steps,
            ),
            dict(
                name="physics_context",
                offset=97 + 29 * c.action_history_steps,
                size=c.context_dim,
            ),
        ]
        canonical = [
            ("root_world_z_m", 1),
            ("gravity_root_local", 3),
            ("root_linear_velocity_local", 3),
            ("root_angular_velocity_local", 3),
            ("joint_positions_teacher_order", 29),
            ("joint_velocities_teacher_order", 29),
        ]
        delta = [
            ("root_translation_body_m", 3),
            ("root_rotation_vector_body_rad", 3),
            ("root_linear_velocity_change_body", 3),
            ("root_angular_velocity_change_body", 3),
            ("joint_position_change_teacher_order", 29),
            ("joint_velocity_change_teacher_order", 29),
        ]

        def offsets(values):
            result = []
            offset = 0
            for name, size in values:
                result.append(dict(name=name, offset=offset, size=size))
                offset += size
            return result

        return dict(
            input_width=self.width,
            input_blocks=blocks,
            canonical_state_blocks=offsets(canonical),
            issued_action_history_steps=[
                dict(step=index, offset=97 + 29 * index, size=29)
                for index in range(c.action_history_steps)
            ],
            history_order="oldest to latest",
            residual_width=self.model.residual_dim,
            residual_blocks=(
                []
                if c.prediction_mode == "official_gencoord"
                else offsets(delta)
            ),
            index_convention="zero-based offset; size gives exclusive end",
        )

    @torch.no_grad()
    def observe(self, state, action, history, context=None):
        values = (
            self.model.features(state, action, history, context)
            - self.model.input_mean
        ) / self.model.input_scale
        values = values.reshape(-1, self.width)
        finite = torch.isfinite(values)
        maximum = (
            torch.where(finite, values.abs(), torch.zeros_like(values))
            .amax(0)
            .double()
        )
        raw = action.reshape(-1, 29)
        raw_max = (
            torch.where(torch.isfinite(raw), raw.abs(), torch.zeros_like(raw))
            .amax(0)
            .double()
        )
        self.stats[: self.width].copy_(
            torch.maximum(self.stats[: self.width], maximum)
        )
        self.stats[self.width : self.width + 29].copy_(
            torch.maximum(self.stats[self.width : self.width + 29], raw_max)
        )
        self.stats[-3].add_(values.shape[0])
        self.stats[-2].add_(1)
        self.stats[-1].add_((~finite).sum())

    def capture(self):
        from contextlib import contextmanager

        @contextmanager
        def scope():
            if self.handle is not None:
                raise RuntimeError(
                    "Input diagnostic hook is already installed"
                )

            def before(module, args, kwargs):
                fields = ("state", "action", "history", "context")
                values = [
                    args[i] if i < len(args) else kwargs.get(name)
                    for i, name in enumerate(fields)
                ]
                self.observe(
                    *values
                )  # no return: forward arguments remain identical

            self.handle = self.model.register_forward_pre_hook(
                before, with_kwargs=True
            )
            try:
                yield self
            finally:
                self.handle.remove()
                self.handle = None

        return scope()

    def report(self, *, reset=True):
        values = (
            self.stats.detach().cpu().tolist()
        )  # one packed readback, never in the hook
        feature = values[: self.width]
        result = dict(
            samples=int(values[-3]),
            forward_calls=int(values[-2]),
            nonfinite_standardized_values=int(values[-1]),
            standardized_finite_abs_max_by_feature=feature,
            standardized_finite_abs_max_by_block={
                block["name"]: max(
                    feature[block["offset"] : block["offset"] + block["size"]],
                    default=0.0,
                )
                for block in self.layout()["input_blocks"]
            },
            standardized_current_action_abs_max_by_dimension=feature[71:100]
            if self.model.config.reference_semantics
            else feature[68:97],
            raw_current_action_abs_max_by_dimension=values[
                self.width : self.width + 29
            ],
            interpretation="Observed forward inputs only; includes fixed-probe imagined rollouts inside trainer.update; no clipping or gating",
        )
        if reset:
            self.stats.zero_()
        return result

    @torch.no_grad()
    def receipt(
        self, training_inputs, *, actor=None, distributed=None, chunk_size=4096
    ):
        """Only normalization statistics/ranges, never learned network weights."""
        state, action, _, history, *extra = training_inputs
        context = extra[0] if extra else None
        reference = WorldModelInputDiagnostics(self.model)
        for start in range(0, len(state), chunk_size):
            stop = start + chunk_size
            reference.observe(
                state[start:stop],
                action[start:stop],
                history[start:stop],
                None if context is None else context[start:stop],
            )
        if distributed is not None and distributed.is_initialized():
            distributed.all_reduce(
                reference.stats[:-3], op=torch.distributed.ReduceOp.MAX
            )
            distributed.all_reduce(
                reference.stats[-3:], op=torch.distributed.ReduceOp.SUM
            )
        c = self.model.config
        actor_std = None
        if actor is not None:
            start = actor.contract.state_dim
            actor_std = (
                actor.target_std[start : start + 29]
                .detach()
                .to(self.model.input_mean)
            )
            if actor_std.shape != (29,):
                raise ValueError(
                    "Actor action denormalization statistics must have 29 dimensions"
                )
        buffers = [
            self.model.input_mean,
            self.model.input_scale,
            self.model.delta_mean,
            self.model.delta_scale,
            self.model.normalizer_count.reshape(1),
        ]
        if actor_std is not None:
            buffers.append(actor_std)
        packed = (
            torch.cat([value.double() for value in buffers]).cpu().tolist()
        )
        offset = 0
        stats = {}
        for name, size in [
            ("input_mean", self.width),
            ("input_scale", self.width),
            ("delta_mean", self.model.residual_dim),
            ("delta_scale", self.model.residual_dim),
            ("normalizer_count", 1),
        ]:
            stats[name] = packed[offset : offset + size]
            offset += size
        count = int(stats.pop("normalizer_count")[0])
        floor = float(
            self.model.input_scale.new_tensor(c.minimum_scale).double().cpu()
        )
        input_floor = [
            i for i, value in enumerate(stats["input_scale"]) if value <= floor
        ]
        delta_floor = [
            i for i, value in enumerate(stats["delta_scale"]) if value <= floor
        ]
        training_reference = reference.report()
        training_reference["feature_batches"] = training_reference.pop(
            "forward_calls"
        )
        training_reference["interpretation"] = (
            "Normalized features on exact valid real training inputs; no model predictions; maxima merged across ranks"
        )
        result = dict(
            schema="world_model_input_diagnostics_v1",
            contains_network_weights=False,
            layout=self.layout(),
            normalizer_source=(
                "continuous newly collected real transitions; all environments"
                if c.reference_semantics
                else "initial real training replay; all environments"
            ),
            normalizer_samples_global=count,
            minimum_scale=c.minimum_scale,
            **stats,
            input_scale_at_floor_indices=input_floor,
            input_scale_at_floor_count=len(input_floor),
            delta_scale_at_floor_indices=delta_floor,
            delta_scale_at_floor_count=len(delta_floor),
            floor_interpretation="stored scale at floor; raw pre-clamp variance is not reconstructed",
            current_action_input_scale=stats["input_scale"][71:100]
            if c.reference_semantics
            else stats["input_scale"][68:97],
            action_history_input_scales=[]
            if c.reference_semantics
            else [
                stats["input_scale"][97 + i * 29 : 126 + i * 29]
                for i in range(c.action_history_steps)
            ],
            real_training_input_reference=training_reference,
            imagination_reports=[],
        )
        if actor_std is not None:
            std = packed[offset : offset + 29]
            result.update(
                actor_action_denormalization_std=std,
                actor_std_source="loaded Actor target_std action slice, including its existing minimum .01; data buffer, not learned weights",
                actor_std_over_current_action_input_scale=[
                    a / b
                    for a, b in zip(
                        std,
                        stats["input_scale"][71:100]
                        if c.reference_semantics
                        else stats["input_scale"][68:97],
                    )
                ],
                actor_std_over_history_action_input_scales=[]
                if c.reference_semantics
                else [
                    [
                        a / b
                        for a, b in zip(
                            std,
                            stats["input_scale"][97 + i * 29 : 126 + i * 29],
                        )
                    ]
                    for i in range(c.action_history_steps)
                ],
            )
        return result
