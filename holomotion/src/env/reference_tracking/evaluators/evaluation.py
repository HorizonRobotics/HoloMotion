"""Deterministic complete-clip scoring for the small reproduction benchmark."""

import hashlib
import time
from pathlib import Path

import torch

from holomotion.src.env.reference_tracking.mdp import MAX_STEP_REWARD
from holomotion.src.env.reference_tracking.motion import CONTROL_DT
from holomotion.src.env.reference_tracking.evaluators.reward_diagnostics import (
    DIAGNOSTIC_COLUMNS,
    scored_prefix,
    summarize_reward_risk,
)
from holomotion.src.env.reference_tracking.evaluators.tracking_metrics import (
    metric_views,
)


def full_clip_scores(returns, planned_transitions):
    if (
        returns.shape != planned_transitions.shape
        or (planned_transitions <= 0).any()
        or not torch.isfinite(returns).all()
    ):
        raise ValueError(
            "Complete-clip scores require finite returns "
            "and positive planned lengths"
        )
    return returns / (MAX_STEP_REWARD * planned_transitions)


class FullClipEvaluator:
    def __init__(
        self,
        model,
        motion,
        mdp,
        *,
        device,
        history_length=10,
        future_frames=10,
        capture_graph=True,
        evaluation_mode="native",
        continue_after_failure=False,
    ):
        from holomotion.src.env.reference_tracking.warp_backend import (
            WarpTrackingBackend,
        )

        if evaluation_mode == "canonical_gpu_v1":
            from holomotion.src.env.reference_tracking.canonical_gpu import (  # noqa: E501
                backend as canonical_backend,
            )

            backend = canonical_backend.CanonicalEvaluationBackend
        elif evaluation_mode == "deterministic_g1_v1":
            from holomotion.src.env.reference_tracking.deterministic_gpu import (  # noqa: E501
                DeterministicTrackingBackend,
            )

            backend = DeterministicTrackingBackend
        elif evaluation_mode == "c5_training_plant":
            from holomotion.src.env.reference_tracking import benchmark_backend

            backend = benchmark_backend.BenchmarkWorlds
        elif evaluation_mode == "native":
            backend = WarpTrackingBackend
        else:
            raise ValueError(f"Unknown evaluation mode: {evaluation_mode}")
        self.continue_after_failure = bool(continue_after_failure)
        self.evaluation_mode = evaluation_mode
        self.motion, self.mdp = motion, mdp
        self.history_length, self.future_frames = history_length, future_frames
        self.env = backend(
            model,
            motion,
            mdp,
            len(motion.names),
            device=device,
            evaluation=True,
            capture_graph=capture_graph,
        )

        self.env.continue_after_failure = self.continue_after_failure

    @torch.no_grad()
    def evaluate(self, policy, *, progress=None):
        if hasattr(policy, "begin_rollout"):
            policy.begin_rollout()
        start = time.monotonic()
        motion, mdp, env = self.motion, self.mdp, self.env
        ids = torch.arange(env.N, device=env.device)
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(ids, motion.clip_start)
        hist = mdp.obs(env.state(), env.a_prev, env.xi, env.f)[:, None].repeat(
            1, self.history_length, 1
        )
        returns = torch.zeros(env.N, device=env.device)
        elapsed = torch.zeros(env.N, dtype=torch.long, device=env.device)
        planned = motion.clip_len - 1
        body_error_sum = torch.zeros_like(returns)
        root_error_sum = torch.zeros_like(returns)
        continue_full = getattr(self, "continue_after_failure", False)
        full_elapsed = torch.zeros_like(elapsed)
        full_returns = torch.zeros_like(returns)
        full_body_error_sum = torch.zeros_like(returns)
        full_root_error_sum = torch.zeros_like(returns)
        first_failure = torch.full_like(elapsed, -1)
        legacy_masks = []
        trace = {
            name: []
            for name in (
                "clip_id",
                "reference_frame",
                "next_state",
                "action",
                "reward",
                "terminated",
                "ended",
                "reward_diagnostics",
                "next_root_rotation_matrix",
                "global_tracked_body_error_mm",
                "root_position_error_mm",
            )
        }
        max_steps = int(planned.max())
        for step in range(max_steps):
            active = ~env.done_eval
            legacy_active = active & ~env.failed_eval
            observation = mdp.obs(env.state(), env.a_prev, env.xi, env.f)
            if step:
                hist = torch.cat((hist[:, 1:], observation[:, None]), 1)
            goal = motion.goal(env.f, self.future_frames)
            action = (
                policy.rollout_action(observation, goal)
                if hasattr(policy, "rollout_action")
                else policy(hist, goal)
            )
            transition = env.step(action)
            scored_state = env.state()
            terms = transition["terms"]
            diagnostic = torch.stack(
                (
                    terms["track"],
                    mdp.cfg.w_action_rate * CONTROL_DT * terms["action_rate"],
                    mdp.cfg.w_joint_limit * CONTROL_DT * terms["joint_limit"],
                    terms["e_body_pos"],
                    terms["e_body_ori"],
                    terms["e_root_pos"],
                    (motion.root_p[env.f, 2] - scored_state[0][:, 2]).abs(),
                    (
                        motion.root_R[env.f, 2, 2] - scored_state[1][:, 2, 2]
                    ).abs(),
                ),
                -1,
            )
            root = scored_state[0]
            root_error = (root - motion.root_p[env.f]).norm(dim=-1)
            bp = mdp.kin.forward(*scored_state)[0]
            body_error = (bp - motion.body_p[env.f]).norm(dim=-1).mean(-1)
            packet = dict(
                clip_id=ids,
                reference_frame=env.f,
                next_state=transition["s1"],
                action=transition["a"],
                reward=transition["r"],
                terminated=transition["term"],
                ended=transition["done"],
                reward_diagnostics=diagnostic,
                next_root_rotation_matrix=scored_state[1],
                global_tracked_body_error_mm=1000 * body_error,
                root_position_error_mm=1000 * root_error,
            )
            for name, value in packet.items():
                trace[name].append(value[active].cpu())
            if continue_full:
                legacy_masks.append(legacy_active[active].cpu())
            first_failure = torch.where(
                active & transition["term"] & (first_failure < 0),
                step + 1,
                first_failure,
            )
            returns += legacy_active * transition["r"]
            elapsed += legacy_active
            full_returns += active * transition["r"]
            full_elapsed += active
            root_error_sum += legacy_active * root_error
            full_root_error_sum += active * root_error
            # These errors supplement the paper's score and failure counts.
            body_error_sum += legacy_active * body_error
            full_body_error_sum += active * body_error
            if progress is not None and (step + 1) % 1000 == 0:
                progress(
                    dict(
                        evaluation_step=step + 1,
                        completed_clips=int(env.done_eval.sum()),
                        total_clips=env.N,
                    )
                )
            if env.done_eval.all():
                break
        if not env.done_eval.all():
            raise RuntimeError(
                "Complete-clip evaluator did not finish every planned trial"
            )
        if continue_full and not torch.equal(full_elapsed, planned):
            raise RuntimeError(
                "Full-horizon evaluation did not cover "
                "every planned transition"
            )
        scores = full_clip_scores(returns, planned)
        self.last_trace = {
            name: torch.cat(values) for name, values in trace.items()
        }
        self.last_trace.update(
            clip_names=motion.names,
            clip_start=motion.clip_start.cpu(),
            clip_length=motion.clip_len.cpu(),
            clip_failed=env.failed_eval.cpu().clone(),
            first_failure_step=first_failure.cpu(),
            state_convention=(
                "root XYZ, WXYZ, world linear/angular velocities, "
                "29 SDK joints, 29 velocities"
            ),
            control_interval_s=0.02,
            reward_diagnostic_columns=DIAGNOSTIC_COLUMNS,
            reward_replay_contract=dict(
                batch_size=env.N,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                root_rotation=(
                    "next_root_rotation_matrix preserves "
                    "the exact scored matrix"
                ),
                reference_construction=(
                    "Rebuild the motion library under the recorded "
                    "matmul precision"
                ),
            ),
        )
        # The full trace retains post-failure trajectories. Legacy risk/reward
        # diagnostics still see only frames through the first failure.
        legacy_trace = self.last_trace
        if continue_full:
            mask = torch.cat(legacy_masks)
            self.last_trace["legacy_scored"] = mask
            legacy_trace = scored_prefix(self.last_trace)
            self.last_trace["failure_handling"] = (
                "continue_without_reset_until_clip_end"
            )
        clips = [
            dict(
                name=name,
                normalized_return=float(scores[i]),
                total_reward=float(returns[i]),
                failed=bool(env.failed_eval[i]),
                planned_steps=int(planned[i]),
                executed_steps=int(elapsed[i]),
                mean_global_tracked_body_error_mm=float(
                    1000 * body_error_sum[i] / elapsed[i].clamp_min(1)
                ),
                mean_root_position_error_mm=float(
                    1000 * root_error_sum[i] / elapsed[i].clamp_min(1)
                ),
            )
            for i, name in enumerate(motion.names)
        ]
        if continue_full:
            for i, clip in enumerate(clips):
                clip.update(
                    evaluated_steps=int(full_elapsed[i]),
                    first_failure_step=None
                    if first_failure[i] < 0
                    else int(first_failure[i]),
                    first_failure_time_s=None
                    if first_failure[i] < 0
                    else int(first_failure[i]) * CONTROL_DT,
                    mean_global_tracked_body_error_mm_until_failure=clip[
                        "mean_global_tracked_body_error_mm"
                    ],
                    mean_root_position_error_mm_until_failure=clip[
                        "mean_root_position_error_mm"
                    ],
                    mean_global_tracked_body_error_mm=float(
                        1000 * full_body_error_sum[i] / full_elapsed[i]
                    ),
                    mean_root_position_error_mm=float(
                        1000 * full_root_error_sum[i] / full_elapsed[i]
                    ),
                    full_trajectory_normalized_return=float(
                        full_returns[i] / (MAX_STEP_REWARD * planned[i])
                    ),
                )
        result = dict(
            evaluation_protocol=(
                env.canonical.metadata()
                if self.evaluation_mode
                in ("canonical_gpu_v1", "deterministic_g1_v1")
                else {"mode": "native"}
            ),
            evaluation_mode=self.evaluation_mode,
            new_evaluation_protocol=self.evaluation_mode != "native",
            baseline_rebuild_required=self.evaluation_mode != "native",
            scope=(
                "Training-set benchmark; deterministic complete clips "
                "starting at frame zero"
            ),
            reward_denominator=(
                "0.1 multiplied by full planned transitions, "
                "including unexecuted failure tails"
            ),
            normalized_return=float(scores.mean()),
            failed_clips=int(env.failed_eval.sum()),
            frame_weighted_normalized_return=float(
                returns.sum() / (MAX_STEP_REWARD * planned.sum())
            ),
            evaluated_clips=env.N,
            clips=clips,
            reward_risk=summarize_reward_risk(
                legacy_trace,
                clips,
                term_height=mdp.cfg.term_height,
                term_tilt=mdp.cfg.term_tilt,
            ),
            elapsed_s=time.monotonic() - start,
            observation_noise=False,
            reset_noise=False,
            domain_randomization=False,
            foot_friction=1.0,
            physics_status=env.status_summary(),
        )
        if continue_full:
            result["evaluation_protocol"] = dict(
                result["evaluation_protocol"],
                failure_handling="continue_without_reset_until_clip_end",
                tracking_error_scope="full_reference_duration_all_trials_v1",
                tracking_evaluator_sha256=hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
            )
            result.update(
                tracking_error_scope=(
                    "full_reference_duration_including_post_failure"
                ),
                evaluation_coverage_pct=100.0,
                mean_global_tracked_body_error_mm=sum(
                    c["mean_global_tracked_body_error_mm"] for c in clips
                )
                / len(clips),
                mean_root_position_error_mm=sum(
                    c["mean_root_position_error_mm"] for c in clips
                )
                / len(clips),
                reward_denominator=(
                    "0.1 multiplied by full planned transitions, "
                    "post-failure rewards zero-scored in legacy Return"
                ),
                full_trajectory_normalized_return=float(
                    full_clip_scores(full_returns, planned).mean()
                ),
                scope=(
                    "Full reference duration, including failed "
                    "trajectories; success/legacy Return/completion retain "
                    "first-failure semantics"
                ),
                legacy_completion_scope=(
                    "executed_steps counts through first failure; "
                    "evaluated_steps counts full trajectory"
                ),
                evaluation_passes=1,
                metric_views=metric_views(clips),
            )
        self.last_trace["evaluation_protocol"] = dict(
            result["evaluation_protocol"]
        )
        return result
