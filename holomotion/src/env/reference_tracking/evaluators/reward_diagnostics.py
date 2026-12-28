"""Reward and survival diagnostics for complete-clip evaluation.

These supplementary metrics do not change rewards, termination, or scoring.
A dense mean reward cannot mathematically rank whole-clip binary success.
"""

import math

import torch

from holomotion.src.env.reference_tracking.mdp import MAX_STEP_REWARD

DIAGNOSTIC_COLUMNS = (
    "tracking_reward",
    "action_rate_penalty",
    "joint_limit_penalty",
    "body_position_squared_error",
    "body_orientation_squared_error",
    "root_position_squared_error",
    "height_error_m",
    "tilt_error",
)


def scored_prefix(trace):
    """Select legacy scored rows from an optional full-duration trace."""
    if "legacy_scored" not in trace:
        return trace
    mask = trace["legacy_scored"]
    if mask.dtype != torch.bool or mask.shape != trace["reward"].shape:
        raise ValueError("Invalid legacy scoring mask")
    result = {k: v for k, v in trace.items() if k != "legacy_scored"}
    for key in (
        "clip_id",
        "reference_frame",
        "next_state",
        "action",
        "reward",
        "terminated",
        "ended",
        "reward_diagnostics",
        "next_root_rotation_matrix",
    ):
        if key in result:
            result[key] = result[key][mask]
    return result


def summarize_reward_risk(trace, clips, *, term_height, term_tilt):
    """Aggregate actual scored frames, retaining zero reward on failure tails.

    Margins describe observed frames through and including first failure.
    No values are imputed for the unexecuted tail of a failed clip.
    """
    trace = scored_prefix(trace)
    native_values = trace["reward_diagnostics"]
    values = native_values.double()
    # Preserve the native comparison boundary before promoting to float64.
    # For example, float32(0.8) is slightly larger than Python float(0.8).
    height_threshold = torch.as_tensor(
        term_height, dtype=native_values.dtype, device=native_values.device
    ).double()
    tilt_threshold = torch.as_tensor(
        term_tilt, dtype=native_values.dtype, device=native_values.device
    ).double()
    reward = trace["reward"].double()
    cid = trace["clip_id"]
    if values.shape != (len(reward), len(DIAGNOSTIC_COLUMNS)):
        raise ValueError("Unexpected reward diagnostic shape")
    if not torch.isfinite(values).all() or not torch.isfinite(reward).all():
        raise ValueError("Nonfinite scored reward diagnostics")
    reconstructed = values[:, :3].sum(-1)
    # Preserve the existing independent analysis tolerance.
    torch.testing.assert_close(reconstructed, reward, rtol=2e-5, atol=2e-6)
    rows = []
    for i, clip in enumerate(clips):
        select = cid == i
        observed = values[select]
        n, planned = len(observed), clip["planned_steps"]
        if n != clip["executed_steps"] or not 0 < n <= planned:
            raise ValueError("Reward diagnostics do not cover scored frames")
        terminated = trace["terminated"][select].bool()
        failed = bool(clip["failed"])
        if bool(terminated.any()) != failed or bool(terminated[:-1].any()):
            raise ValueError("Trace must stop at the first physical failure")
        height_margin = height_threshold - observed[:, 6]
        tilt_margin = tilt_threshold - observed[:, 7]
        risk = torch.minimum(
            height_margin / height_threshold, tilt_margin / tilt_threshold
        )
        breached = (height_margin < 0) | (tilt_margin < 0)
        if not torch.equal(breached, terminated):
            raise ValueError(
                "Recorded margins disagree with native termination"
            )
        failure = None
        if failed:
            causes = []
            if height_margin[-1] < 0:
                causes.append("height")
            if tilt_margin[-1] < 0:
                causes.append("tilt")
            failure = dict(
                transition=n,
                reference_frame=int(trace["reference_frame"][select][-1]),
                elapsed_s=n * trace["control_interval_s"],
                clip_fraction=n / planned,
                causes=causes,
            )
        reward_mean = float(reward[select].mean())
        contributions = {
            name: float(observed[:, j].sum() / (MAX_STEP_REWARD * planned))
            for j, name in enumerate(DIAGNOSTIC_COLUMNS[:3])
        }
        rows.append(
            dict(
                name=clip["name"],
                failed=failed,
                first_failure=failure,
                executed_fraction=n / planned,
                executed_mean_step_reward=reward_mean,
                # Separates reward density from coverage; their product is
                # the original normalized return, including zero failure tails.
                executed_reward_fraction_of_max=reward_mean / MAX_STEP_REWARD,
                normalized_return=clip["normalized_return"],
                normalized_reward_contributions=contributions,
                min_height_margin_m=float(height_margin.min()),
                min_tilt_margin=float(tilt_margin.min()),
                min_relative_margin=float(risk.min()),
                p05_relative_margin=float(torch.quantile(risk, 0.05)),
                near_failure_frame_fraction=float(
                    (risk <= 0.1).double().mean()
                ),
                last_50_step_mean_reward=float(reward[select][-50:].mean()),
            )
        )
    count = len(rows)
    progress = []
    for fraction in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        survived = 0
        for row, clip in zip(rows, clips, strict=True):
            target = math.ceil(fraction * clip["planned_steps"])
            failure = row["first_failure"]
            survived += failure is None or failure["transition"] > target
        progress.append(
            dict(
                clip_fraction=fraction,
                surviving_clips=survived,
                fraction=survived / count,
            )
        )
    return dict(
        metric="complete_clip_reward_risk_v1",
        population=(
            "The same fixed clips, policy, frames, noise settings, "
            "and failure rules as native SR"
        ),
        success_rate=sum(not row["failed"] for row in rows) / count,
        reward_identity=(
            "normalized_return = executed_fraction "
            "* executed_mean_step_reward / 0.1"
        ),
        failure_tail=(
            "Unexecuted tails contribute zero reward; "
            "risk margins are observed only"
        ),
        near_failure_definition=(
            "min(height_margin / height_threshold, "
            "tilt_margin / tilt_threshold) <= 0.1"
        ),
        failure_thresholds=dict(height_m=term_height, tilt=term_tilt),
        reward_component_max_abs_residual=float(
            (reconstructed - reward).abs().max()
        ),
        equal_clip_normalized_contributions={
            name: sum(
                row["normalized_reward_contributions"][name] for row in rows
            )
            / count
            for name in DIAGNOSTIC_COLUMNS[:3]
        },
        equal_clip_executed_fraction=sum(
            row["executed_fraction"] for row in rows
        )
        / count,
        progress_survival=progress,
        clips=rows,
    )


def replay_reward_audit(trace, make_mdp):
    """Rebuild reference data and replay in the original evaluator batch shape.

    ``make_mdp`` runs inside the recorded precision scope and returns an MDP.
    Padding completed clips preserves batch shape without contributing scores.
    Historical traces need an explicit replay contract before using this audit.
    """
    from holomotion.src.env.reference_tracking.mdp import unflatten_state

    trace = scored_prefix(trace)
    contract = trace["reward_replay_contract"]
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = contract["matmul_allow_tf32"]
        mdp = make_mdp()
        device = mdp.motion.root_p.device
        batch = contract["batch_size"]
        clip_id = trace["clip_id"].long()
        frame = trace["reference_frame"].long()
        logical_step = frame - trace["clip_start"][clip_id] - 1
        if (logical_step < 0).any() or (
            logical_step[1:] < logical_step[:-1]
        ).any():
            raise ValueError(
                "Replay requires chronological complete-clip packets"
            )
        previous = torch.zeros_like(trace["action"])
        for cid in range(batch):
            ids = (clip_id == cid).nonzero().flatten()
            previous[ids[1:]] = trace["action"][ids[:-1]]
        replay = torch.empty_like(trace["reward"])
        boundaries = torch.cat(
            (
                torch.tensor([0]),
                (logical_step[1:] != logical_step[:-1]).nonzero().flatten()
                + 1,
                torch.tensor([len(logical_step)]),
            )
        ).tolist()
        with torch.no_grad():
            for begin, end in zip(
                boundaries[:-1], boundaries[1:], strict=True
            ):
                ids = clip_id[begin:end].to(device)
                if len(ids) != len(ids.unique()):
                    raise ValueError("A replay packet repeats a clip")
                # Use a valid active row for the unused worlds. No cross-world
                # terms exist in MDP.reward; only the GEMM batch shape matters.
                flat = trace["next_state"][begin].to(device).repeat(batch, 1)
                flat[ids] = trace["next_state"][begin:end].to(device)
                state = list(unflatten_state(flat))
                if "next_root_rotation_matrix" in trace:
                    rotation = (
                        trace["next_root_rotation_matrix"][begin]
                        .to(device)
                        .repeat(batch, 1, 1)
                    )
                    rotation[ids] = trace["next_root_rotation_matrix"][
                        begin:end
                    ].to(device)
                    state[1] = rotation
                f = frame[begin].to(device).repeat(batch)
                f[ids] = frame[begin:end].to(device)
                action = trace["action"][begin].to(device).repeat(batch, 1)
                action[ids] = trace["action"][begin:end].to(device)
                prior = previous[begin].to(device).repeat(batch, 1)
                prior[ids] = previous[begin:end].to(device)
                reward = mdp.reward(tuple(state), f, action, prior)
                replay[begin:end] = reward[ids].cpu()
        saved = trace["reward"].cpu()
        torch.testing.assert_close(replay, saved, rtol=2e-5, atol=2e-6)
        return dict(
            frames=len(replay),
            batch_size=batch,
            rtol=2e-5,
            atol=2e-6,
            max_abs_residual=float((replay - saved).abs().max()),
            exact_root_rotation="next_root_rotation_matrix" in trace,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32
