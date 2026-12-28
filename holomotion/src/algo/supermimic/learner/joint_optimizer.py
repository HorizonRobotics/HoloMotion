"""Native Muon for hidden matrices with Adam for remaining model parameters."""

import math
from collections import OrderedDict

import torch
from torch import nn

from holomotion.src.algo.supermimic.models.critic_transformer import DenseTransformerCritic
from holomotion.src.algo.supermimic.models.networks import WorldModel
from holomotion.src.algo.supermimic.models.transformer import SharedTransformerPolicy
from holomotion.src.models.layers.moe_layers import GroupedMoEBlock


def make_muon_optimizer(model, *, lr, betas=(0.9, 0.999)):
    """Select interior matrices in the supported training models."""
    packed_ids = set()
    if isinstance(model, WorldModel):
        linears = [
            layer for layer in model.net if isinstance(layer, nn.Linear)
        ]
        hidden = linears[1:-1]
    elif isinstance(model, DenseTransformerCritic):
        hidden = [
            module
            for module in model.block.mlp.modules()
            if isinstance(module, nn.Linear)
        ]
    elif isinstance(model, SharedTransformerPolicy):
        # The Transformer's feed-forward blocks are internal to its feature
        # space. Input embeddings, attention, router and action head use Adam.
        hidden = []
        for layer in model.net.layers:
            if isinstance(layer, GroupedMoEBlock):
                packed_ids.update(
                    (id(layer.gate_up_proj), id(layer.down_proj))
                )
                mlp = layer.shared_experts
            else:
                mlp = layer.mlp
            hidden.extend(
                module
                for module in mlp.modules()
                if isinstance(module, nn.Linear)
            )
    else:
        raise ValueError(
            f"Unsupported Joint Muon model: {type(model).__name__}"
        )

    hidden_ids = {id(layer.weight) for layer in hidden}
    return _AdamWithMuon(
        model.named_parameters(), hidden_ids, packed_ids, lr=lr, betas=betas
    )


@torch.no_grad()
def _update_packed_muon(parameter, momentum_buffer, group):
    from torch.optim._muon import _adjust_lr

    momentum = group["momentum"]
    a, b, c = group["ns_coefficients"]
    lr = float(group["lr"])
    matrix_lr = _adjust_lr(lr, group["adjust_lr_fn"], parameter.shape[1:])
    for param, grad, buf in zip(
        parameter.split(32),
        parameter.grad.split(32),
        momentum_buffer.split(32),
        strict=True,
    ):
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if group["nesterov"] else buf
        ortho = update.bfloat16()
        transpose = ortho.shape[-2] > ortho.shape[-1]
        if transpose:
            ortho = ortho.mT
        norm = torch.linalg.vector_norm(ortho, dim=(-2, -1), keepdim=True)
        ortho.div_(norm.clamp_min_(group["eps"]))
        for _ in range(group["ns_steps"]):
            gram = ortho.bmm(ortho.mT)
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            ortho = torch.baddbmm(ortho, poly, ortho, beta=a)
        param.mul_(1 - lr * group["weight_decay"])
        param.add_(ortho.mT if transpose else ortho, alpha=-matrix_lr)


class _AdamWithMuon:
    """Expose one optimizer interface over the two native update rules."""

    FORMAT = "supermimic_muon_v1"

    def __init__(self, parameters, hidden_ids, packed_ids, *, lr, betas):
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError(
                "Joint Muon requires PyTorch with torch.optim.Muon"
            )

        self._optimizer_step_post_hooks = OrderedDict()
        adam, muon = [], []
        self.packed = []
        for name, parameter in parameters:
            if not parameter.requires_grad:
                continue
            if id(parameter) in packed_ids:
                if parameter.ndim != 3 or not parameter.is_contiguous():
                    raise ValueError(
                        f"Expected contiguous expert matrices for {name}"
                    )
                # Detached aliases share weight storage but never appear in
                # autograd, model state or global gradient clipping.
                matrices = parameter.detach().unbind()
                self.packed.append((parameter, matrices))
                muon.extend(
                    (f"{name}[{index}]", matrix)
                    for index, matrix in enumerate(matrices)
                )
            elif id(parameter) in hidden_ids and parameter.ndim == 2:
                muon.append((name, parameter))
            else:
                adam.append((name, parameter))
        if not muon or (not adam and not self.packed):
            raise ValueError(
                "Joint Muon requires both Muon and Adam parameters"
            )

        # A single dense expert has no learned router or other Adam parameters.
        adam_group = adam or [{"params": [], "param_names": []}]
        self.adam = torch.optim.Adam(adam_group, lr=lr, betas=betas)
        self.muon = torch.optim.Muon(
            muon, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
        )
        self._batched_muon = (
            bool(self.packed)
            and sum(len(matrices) for _, matrices in self.packed) == len(muon)
            and all(
                parameter.is_cuda and len(matrices) == 1024
                for parameter, matrices in self.packed
            )
        )
        self._packed_momentum = {}

    @property
    def param_groups(self):
        return self.adam.param_groups + self.muon.param_groups

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)
        for parameter, _ in self.packed:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad = parameter.grad.detach()
                parameter.grad.zero_()

    def register_step_post_hook(self, hook):
        return torch.optim.Optimizer.register_step_post_hook(self, hook)

    @torch.no_grad()
    def _step_packed_muon(self):
        (group,) = self.muon.param_groups
        for parameter, matrices in self.packed:
            if parameter.grad is None:
                continue
            momentum = self._packed_momentum.get(parameter)
            if momentum is None:
                momentum = torch.zeros_like(parameter)
                for matrix, view in zip(
                    matrices, momentum.unbind(), strict=True
                ):
                    state = self.muon.state[matrix]
                    saved = state.get("momentum_buffer")
                    if saved is not None:
                        view.copy_(saved)
                    state["momentum_buffer"] = view
                self._packed_momentum[parameter] = momentum
            _update_packed_muon(parameter, momentum, group)

    def step(self):
        if self._batched_muon:
            self._step_packed_muon()
            self.adam.step()
        else:
            try:
                # The learner clips these gradients globally before this step.
                for parameter, matrices in self.packed:
                    if parameter.grad is not None:
                        for matrix, gradient in zip(
                            matrices,
                            parameter.grad.detach().unbind(),
                            strict=True,
                        ):
                            matrix.grad = gradient
                self.muon.step()
                self.adam.step()
            finally:
                for _, matrices in self.packed:
                    for matrix in matrices:
                        matrix.grad = None
        # Fire once, after both child optimizers succeed.
        for hook in tuple(self._optimizer_step_post_hooks.values()):
            hook(self, (), {})

    def state_dict(self):
        return dict(
            format=self.FORMAT,
            adam=self.adam.state_dict(),
            muon=self.muon.state_dict(),
        )

    def load_state_dict(self, state):
        if state.get("format") != self.FORMAT:
            raise ValueError("Expected a Joint Muon optimizer checkpoint")
        for name, optimizer in (("adam", self.adam), ("muon", self.muon)):
            saved_groups = state[name]["param_groups"]
            if [group.get("param_names") for group in saved_groups] != [
                group["param_names"] for group in optimizer.param_groups
            ]:
                raise ValueError(
                    f"Joint Muon {name} checkpoint parameters changed"
                )
        self.adam.load_state_dict(state["adam"])
        self.muon.load_state_dict(state["muon"])
        self._packed_momentum.clear()

    def metadata(self):
        (adam,) = self.adam.param_groups
        (muon,) = self.muon.param_groups
        return dict(
            adam=dict(
                implementation="torch.optim.Adam",
                betas=adam["betas"],
                parameter_names=adam["param_names"],
            ),
            muon=dict(
                implementation="torch.optim.Muon",
                weight_decay=muon["weight_decay"],
                momentum=muon["momentum"],
                nesterov=muon["nesterov"],
                ns_steps=muon["ns_steps"],
                adjust_lr_fn=muon["adjust_lr_fn"],
                effective_lr_multipliers={
                    name: 0.2 * math.sqrt(max(parameter.shape))
                    for name, parameter in zip(
                        muon["param_names"], muon["params"], strict=True
                    )
                },
            ),
        )
