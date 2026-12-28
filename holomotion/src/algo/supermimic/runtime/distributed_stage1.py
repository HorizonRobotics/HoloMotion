"""Synchronous data parallelism for the native JAX Stage 1 learner."""

import os
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta


@contextmanager
def stage1_rank(config):
    import torch
    from torch import distributed as dist

    size = int(os.environ.get("WORLD_SIZE", "1"))
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    visible = os.environ.get(
        "CUDA_VISIBLE_DEVICES", ",".join(map(str, range(local_size)))
    ).split(",")
    if (
        size < 2
        or local_size < 1
        or size % local_size
        or not 0 <= rank < size
        or not 0 <= local_rank < local_size
        or len(visible) != local_size
        or len(set(visible)) != local_size
        or torch.cuda.is_initialized()
    ):
        raise ValueError("Stage 1 requires one torchrun worker per visible GPU")
    # Both JAX and Torch must see the same rank-local device as cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = visible[local_rank]
    for key in ("WARP_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        if os.environ.get(key):
            os.environ[key] = os.path.join(os.environ[key], f"rank-{rank}")
            os.makedirs(os.environ[key], exist_ok=True)
    if getattr(config, "deterministic", False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        yield replace(config, output=config.output / f"rank-{rank}"), Stage1Group(
            torch.device("cuda:0"), rank, size
        )
    finally:
        dist.destroy_process_group()


class Stage1Group:
    """Average owned gradients and merge sufficient statistics across ranks."""

    def __init__(self, device, rank, size):
        self.device = device
        self.rank = rank
        self.size = size

    def seed(self, seed):
        return seed + self.rank

    def metadata(self, config):
        return dict(
            mode=config.stage1_data_parallel,
            rank=self.rank,
            world_size=self.size,
            seed=self.seed(config.seed),
            environments_per_rank=config.num_envs,
            environments_global=config.num_envs * self.size,
            actor_batch_global=config.pi_batch * self.size,
            world_batch_global=config.wm_batch * self.size,
        )

    @staticmethod
    def broadcast_models(learner):
        from torch import distributed as dist

        for module in (learner.pi, learner.wm, learner.critic):
            for value in module.state_dict().values():
                dist.broadcast(value, src=0)

    def assert_synced(self, learner):
        import torch
        from torch import distributed as dist

        for name, module in (("actor", learner.pi), ("world", learner.wm), ("critic", learner.critic)):
            values = torch.cat([value.detach().reshape(-1) for value in module.state_dict().values()])
            reference = values.clone()
            dist.broadcast(reference, src=0)
            equal = (values == reference).all().to(torch.int32)
            dist.all_reduce(equal, op=dist.ReduceOp.MIN)
            if not equal.item():
                raise RuntimeError(f"Distributed {name} state is inconsistent")

    def average_gradients(self, model):
        import torch
        from torch import distributed as dist

        gradients = [
            parameter.grad for parameter in model.parameters() if parameter.requires_grad
        ]
        packed = torch.cat([gradient.reshape(-1) for gradient in gradients])
        dist.all_reduce(packed)
        packed.div_(self.size)
        for gradient, average in zip(
            gradients, packed.split([gradient.numel() for gradient in gradients]), strict=True
        ):
            gradient.copy_(average.view_as(gradient))

    def common_seconds(self, seconds):
        import torch
        from torch import distributed as dist

        duration = torch.tensor(seconds, device=self.device, dtype=torch.float64)
        dist.all_reduce(duration, op=dist.ReduceOp.MIN)
        return duration.item()

    @staticmethod
    def update_norms(updates, valid=None):
        import torch
        from torch import distributed as dist

        parts = []
        active = []
        for norm, values in updates:
            if norm.count >= norm.max_count:
                continue
            rows = values.reshape(-1, values.shape[-1]).float()
            mask = torch.isfinite(rows).all(-1)
            if valid is not None:
                mask &= valid.reshape(-1)
            rows = rows[mask]
            n = len(rows)
            if n:
                var, mean = torch.var_mean(rows, dim=0, correction=0)
                mean, var = mean.double(), var.double()
            else:
                mean = torch.zeros_like(norm.mean, dtype=torch.float64)
                var = torch.zeros_like(mean)
            parts.append(torch.cat((mean.new_tensor([n]), mean * n, (var + mean.square()) * n)))
            active.append(norm)
        if not active:
            return

        packed = torch.cat(parts)
        dist.all_reduce(packed)
        for norm, result in zip(active, packed.split([part.numel() for part in parts]), strict=True):
            count, sums, squares = result[0], *result[1:].chunk(2)
            batch_mean = sums / count.clamp_min(1)
            batch_var = (squares / count.clamp_min(1) - batch_mean.square()).clamp_min(0)
            total = norm.count + count
            denominator = total.clamp_min(1)
            delta = batch_mean - norm.mean
            mean = norm.mean + delta * count / denominator
            var = (norm.var * norm.count + batch_var * count
                   + delta.square() * norm.count * count / denominator) / denominator
            norm.mean.copy_(mean)
            norm.var.copy_(torch.where(count > 0, var, norm.var))
            norm.count.copy_(total)
