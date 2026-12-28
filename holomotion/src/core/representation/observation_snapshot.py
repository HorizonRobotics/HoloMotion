"""Pack an existing native observation snapshot without drawing new noise."""
import torch


def pack_actor_snapshot(snapshot, contract, count, *, proprio_only=False):
    """Reuse the native tracking environment's cached observation corruption per policy step.

    The lifecycle constructs this snapshot with its saved proprio/command noise
    settings. Reading it does not advance history or draw additional noise.
    True simulator states and replay dynamics targets remain uncorrupted.
    """
    if not isinstance(snapshot, dict) or "atomic" not in snapshot:
        raise RuntimeError(
            "Saved-native observation noise requires the current native snapshot"
        )
    atomic = snapshot["atomic"]
    count, frames, links = (
        count,
        contract.command_frames,
        contract.num_links,
    )
    proprio = torch.cat(
        [
            atomic[name].reshape(count, -1)
            for name in (
                "actor_projected_gravity",
                "actor_rel_robot_root_ang_vel",
                "actor_dof_pos",
                "actor_dof_vel",
                "actor_last_action",
            )
        ],
        -1,
    )
    if proprio.shape != (count, contract.proprio_dim):
        raise ValueError(
            "Native corrupted proprio does not match the source Actor contract"
        )
    if proprio_only:
        return proprio
    values = torch.cat(
        (
            atomic["actor_link_target_pos"].reshape(count, frames, links, 3),
            atomic["actor_link_target_rot6d"].reshape(count, frames, links, 6),
        ),
        -1,
    ).flatten(-2)
    mask = atomic["actor_link_link_mask"].reshape(count, links)
    commands = torch.cat(
        (
            values,
            mask[:, None].expand(-1, frames, -1),
            atomic["actor_link_time_offsets"].reshape(count, frames, 1),
            atomic["actor_link_time_valid"].reshape(count, frames, 1),
            atomic["actor_link_reference_height"]
            .reshape(count, 1, 1)
            .expand(-1, frames, -1),
        ),
        -1,
    )
    if commands.shape != (count, frames, contract.command_dim):
        raise ValueError(
            "Native corrupted commands do not match the source Actor contract"
        )
    return proprio, commands
