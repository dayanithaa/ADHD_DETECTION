"""Saccade event extraction & standard angular displacement computation.

Separates detector-specific saccade extraction cleanly:
- Yoo et al. (2024): candidate saccades between consecutive spatially clustered fixations,
  with standard angular displacement θ_i = arccos(u_start · u_end) * 180 / π.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from phase2.config import Phase2Config


def angular_displacement_deg(u_start: tuple[float, float, float], u_end: tuple[float, float, float]) -> float:
    """Standard 3D unit-vector angular separation: θ = arccos(u_start · u_end) × 180 / π."""
    a = np.asarray(u_start, dtype=float)
    b = np.asarray(u_end, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    dot = float(np.dot(a / na, b / nb))
    dot = max(-1.0, min(1.0, dot))
    return round(math.degrees(math.acos(dot)), 5)


def extract_yoo_saccades(
    yoo_fixations: list[dict[str, Any]],
    cfg: Phase2Config,
) -> list[dict[str, Any]]:
    """Extract candidate saccadic movements between consecutive Yoo fixation clusters.

    Yoo et al. (2024) describes a saccade as gaze movement from one point to another
    without providing a complete velocity/onset-offset detector. Candidate saccades
    are extracted between consecutive valid fixation clusters and explicitly labeled
    `yoo_interfixation_saccade_inspired`.
    """
    if len(yoo_fixations) < 2:
        return []

    saccades: list[dict[str, Any]] = []
    for prev_f, next_f in zip(yoo_fixations[:-1], yoo_fixations[1:]):
        start_ms = float(prev_f["end_timestamp_ms"])
        end_ms = float(next_f["start_timestamp_ms"])
        dur_ms = end_ms - start_ms
        # Reject overlapping or implausibly long invalid-gap intervals
        if dur_ms < cfg.yoo_min_saccade_duration_ms or dur_ms > 1000.0:
            continue

        u_start = (
            float(prev_f["unit_gaze_x"]),
            float(prev_f["unit_gaze_y"]),
            float(prev_f["unit_gaze_z"]),
        )
        u_end = (
            float(next_f["unit_gaze_x"]),
            float(next_f["unit_gaze_y"]),
            float(next_f["unit_gaze_z"]),
        )
        theta_deg = angular_displacement_deg(u_start, u_end)

        saccades.append(
            {
                "participant_id": prev_f["participant_id"],
                "task_id": prev_f["task_id"],
                "trial_id": prev_f["trial_id"],
                "detector_name": "yoo_interfixation_saccade_inspired",
                "start_timestamp_ms": round(start_ms, 3),
                "end_timestamp_ms": round(end_ms, 3),
                "duration_ms": round(dur_ms, 3),
                "start_gaze_dir_x": u_start[0],
                "start_gaze_dir_y": u_start[1],
                "start_gaze_dir_z": u_start[2],
                "end_gaze_dir_x": u_end[0],
                "end_gaze_dir_y": u_end[1],
                "end_gaze_dir_z": u_end[2],
                "angular_displacement_deg": theta_deg,
                "peak_angular_velocity_deg_s": np.nan,  # Not claimed from Yoo spatial detector
                "validity_status": "valid" if not math.isnan(theta_deg) else "invalid_angle",
            }
        )
    return saccades
