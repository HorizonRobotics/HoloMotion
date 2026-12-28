"""Kinematic locomotion labels based on root and lower-body motion."""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass
class LocomotionRules:
    version: str = "loco_lowerbody_v3"
    min_seconds: float = 1.0
    min_planar_path_m: float = .08
    max_root_height_range_m: float = .12
    max_root_tilt_deg: float = 20.0
    min_leg_range_rad: float = .15
    min_foot_contact_fraction: float = .7


def label_locomotion(root_pos, root_quat_wxyz, dof_pos, joint_names, fps, *, source_id, foot_contact=None, rules=None, certified_locomotion_provenance=False):
    """Approve a continuous reference segment, never a whole mixed-content clip.

    Generated locomotion provenance retains root/pose checks. Other sources
    additionally require recorded foot
    contacts and alternating left/right leg movement. Unknown remains ineligible.
    """
    rules = rules or LocomotionRules()
    root_pos, quat, q = map(np.asarray, (root_pos, root_quat_wxyz, dof_pos))
    left = [i for i, n in enumerate(joint_names) if n.startswith("left_") and any(k in n for k in ("hip_pitch", "knee"))]
    right = [i for i, n in enumerate(joint_names) if n.startswith("right_") and any(k in n for k in ("hip_pitch", "knee"))]
    reasons = []
    if len(q) < max(3, int(fps * rules.min_seconds)) or not left or not right:
        return {"eligible": False, "status": "insufficient_evidence", "reasons": ["short_segment_or_missing_joint_contract"], "rule": asdict(rules)}
    if not all(np.isfinite(a).all() for a in (root_pos, quat, q)):
        return {"eligible": False, "status": "invalid", "reasons": ["nonfinite_reference"], "rule": asdict(rules)}
    height_range = float(np.ptp(root_pos[:, 2]))
    planar_path = float(np.linalg.norm(np.diff(root_pos[:, :2], axis=0), axis=-1).sum())
    norm = np.linalg.norm(quat, axis=-1)
    z_alignment = 1 - 2 * ((quat[:, 1] / norm) ** 2 + (quat[:, 2] / norm) ** 2)
    tilt = float(np.max(np.degrees(np.arccos(np.clip(z_alignment, -1, 1)))))
    leg_range = float(min(np.max(np.ptp(q[:, left], axis=0)), np.max(np.ptp(q[:, right], axis=0))))
    if height_range > rules.max_root_height_range_m or tilt > rules.max_root_tilt_deg:
        reasons.append("non_level_locomotion_pose")
    known_standing = bool(certified_locomotion_provenance and planar_path < .03 and leg_range < .1 and float(np.median(root_pos[:, 2])) > .55)
    if not known_standing and (planar_path < rules.min_planar_path_m or leg_range < rules.min_leg_range_rad):
        reasons.append("locomotion_not_established")
    contact_fraction = None
    if foot_contact is not None:
        contact_fraction = float(np.any(foot_contact, axis=-1).mean())
        if contact_fraction < rules.min_foot_contact_fraction:
            reasons.append("jump_or_insufficient_foot_support")
    elif not certified_locomotion_provenance:
        reasons.append("unverified_contact_for_mined_motion")
    # Reject synchronized bilateral leg excursions, e.g. squats/jumps.
    dl = np.diff(q[:, left[0]])
    dr = np.diff(q[:, right[0]])
    alternating = float(np.mean(dl * dr < 0))
    if not certified_locomotion_provenance and alternating < .35:
        reasons.append("alternating_gait_not_established")
    return {"eligible": not reasons, "status": "confirmed_by_kinematic_rule" if not reasons else "excluded_or_uncertain", "source_id": source_id, "reasons": reasons,
            "metrics": {"height_range_m": height_range, "root_tilt_deg": tilt, "planar_path_m": planar_path, "leg_range_rad": leg_range, "contact_fraction": contact_fraction, "opposite_leg_motion_fraction": alternating, "known_standing": known_standing}, "rule": asdict(rules)}


def reference_locomotion_labels(arrays, joint_names, body_names, source_id, fps=50, radius=50, stride=10, certified_locomotion_provenance=False):
    root = arrays["ref_root_pos"]
    quat = arrays["ref_root_rot"][:, [3, 0, 1, 2]]
    q = arrays["ref_dof_pos"]
    positions = arrays["ref_rg_pos"]
    indices = [body_names.index("left_ankle_roll_link"), body_names.index("right_ankle_roll_link")]
    foot_z = positions[:, indices, 2]
    floor = np.quantile(foot_z, .02)
    contact = foot_z <= floor + .04
    eligible = np.zeros(len(q), dtype=bool)
    records = []
    for start in range(0, len(q), stride):
        stop = min(start + stride, len(q))
        left, right = max(0, start - radius), min(len(q), stop + radius)
        record = label_locomotion(root[left:right], quat[left:right], q[left:right], joint_names, fps, source_id=source_id, foot_contact=contact[left:right], certified_locomotion_provenance=certified_locomotion_provenance, rules=LocomotionRules())
        record.update(start=start, stop=stop, evidence_start=left, evidence_stop=right, contact_semantics="reference_FK_height_proxy_not_measured_force")
        eligible[start:stop] = record["eligible"]
        records.append(record)
    return eligible, records
