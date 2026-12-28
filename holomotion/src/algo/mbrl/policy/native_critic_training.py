"""Real-data critic normalization and strict checkpoint initialization."""

import torch


@torch.no_grad()
def update_native_critic_normalizer(
    critic, features, distributed=None, *, synchronize=False
):
    if features is not None:
        if not bool(torch.isfinite(features).all()):
            raise FloatingPointError(
                "Nonfinite real native Critic input before EMA update"
            )
        critic.native.obs_normalizer.update(features.detach())
        critic.normalizer_updates.add_(1)
    calls = int(critic.normalizer_updates)
    if (
        distributed is not None
        and distributed.is_available()
        and distributed.is_initialized()
        and (synchronize or calls % critic.sync_interval == 0)
    ):

        class Sync:
            num_processes = distributed.get_world_size()

            @staticmethod
            def reduce(value, reduction):
                assert reduction == "mean"
                value = value.clone()
                distributed.all_reduce(value)
                return value / distributed.get_world_size()

        critic.native.obs_normalizer.sync_stats_across_processes(Sync())


def load_native_critic_checkpoint(critic, path):
    """Called only on the execution node; exact keys and shapes are required."""
    from pathlib import Path
    import hashlib
    from safetensors.torch import load_file

    path = Path(path)
    state = load_file(str(path), device=str(next(critic.parameters()).device))
    critic.native.load_state_dict(state, strict=True)
    for name, value in critic.native.state_dict().items():
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite source Critic tensor: " + name)
    if int(critic.normalizer_count) <= 0 or bool(
        (critic.native.obs_normalizer._std < 0).any()
    ):
        raise ValueError("Source Critic has invalid observation statistics")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            sha.update(chunk)
    return dict(
        weight_source="native PPOCritic strict state_dict including EMA",
        sha256=sha.hexdigest(),
        bytes=path.stat().st_size,
        normalizer=critic.normalization_spec(),
    )
