"""Paper-specific eye-tracking feature calculations (Sections 9 & 10 of Research Brief).

Strictly separates:
- Yoo et al. (2024): Fixation/saccade count, total, mean, max; saccade degree mean/SD/total;
  mean X/Y calibrated gaze; screen duration; hit count; elapsed task time.
- Wiebe et al. (2024): Mean saccade duration (NDP), Fixation duration CV (NDP & DP),
  Saccade peak velocity CV (NDP) — marked unavailable when acquisition/preprocessing
  cannot meet strict binocular/high-rate requirements.
- Azevedo et al. (2026): I-VT fixation count/mean/CV, gaze path length over contiguous valid
  segments (never bridging invalid gaps), interfixation interval SD.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from phase2.config import Phase2Config


def _duration_summary(events: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    """Paper-defined summary: count=N, total=Σd_i, mean=Σd_i/N, max=max(d_i)."""
    n = len(events)
    if n == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_total_duration_ms": 0.0,
            f"{prefix}_mean_duration_ms": np.nan,
            f"{prefix}_max_duration_ms": np.nan,
        }
    durs = np.array([float(e["duration_ms"]) for e in events], dtype=float)
    return {
        f"{prefix}_count": int(n),
        f"{prefix}_total_duration_ms": round(float(np.sum(durs)), 3),
        f"{prefix}_mean_duration_ms": round(float(np.mean(durs)), 3),
        f"{prefix}_max_duration_ms": round(float(np.max(durs)), 3),
    }


def compute_yoo_features(
    trial_frames_df: pd.DataFrame,
    yoo_fixations: list[dict[str, Any]],
    yoo_saccades: list[dict[str, Any]],
    trial_meta_row: dict[str, Any] | None,
    trial_responses_df: pd.DataFrame | None,
    cfg: Phase2Config,
) -> dict[str, Any]:
    """Compute Yoo et al. (2024) paper-aligned eye-tracking & task features for one trial."""
    feats: dict[str, Any] = {}
    feats.update(_duration_summary(yoo_fixations, "yoo_fixation"))
    feats.update(_duration_summary(yoo_saccades, "yoo_saccade"))

    # Saccade angular displacement (standard calculation θ = arccos(u_start·u_end)*180/π)
    degs = np.array(
        [float(s["angular_displacement_deg"]) for s in yoo_saccades if np.isfinite(s.get("angular_displacement_deg", np.nan))],
        dtype=float,
    )
    if len(degs) > 0:
        feats["yoo_saccade_degree_mean"] = round(float(np.mean(degs)), 5)
        feats["yoo_saccade_degree_sd"] = round(float(np.std(degs, ddof=1)), 5) if len(degs) >= 2 else np.nan
        feats["yoo_saccade_degree_total"] = round(float(np.sum(degs)), 5)
    else:
        feats["yoo_saccade_degree_mean"] = np.nan
        feats["yoo_saccade_degree_sd"] = np.nan
        feats["yoo_saccade_degree_total"] = np.nan

    # Mean calibrated X/Y gaze coordinates + screen-valid duration
    if not trial_frames_df.empty and "cal_gaze_valid" in trial_frames_df.columns:
        valid_df = trial_frames_df[trial_frames_df["cal_gaze_valid"].astype(bool)].sort_values("frame_timestamp_ms")
        if not valid_df.empty:
            feats["yoo_mean_gaze_x_px"] = round(float(valid_df["cal_gaze_x_px"].mean()), 3)
            feats["yoo_mean_gaze_y_px"] = round(float(valid_df["cal_gaze_y_px"].mean()), 3)
            # Screen-valid duration: sum of contiguous valid frame intervals (<= max_frame_gap_ms)
            ts = valid_df["frame_timestamp_ms"].to_numpy(dtype=float)
            screen_dur_ms = 0.0
            for k in range(1, len(ts)):
                dt = float(ts[k] - ts[k - 1])
                if 0.0 < dt <= cfg.max_frame_gap_ms:
                    screen_dur_ms += dt
            feats["yoo_screen_valid_duration_ms"] = round(screen_dur_ms, 3)
        else:
            feats["yoo_mean_gaze_x_px"] = np.nan
            feats["yoo_mean_gaze_y_px"] = np.nan
            feats["yoo_screen_valid_duration_ms"] = 0.0
    else:
        feats["yoo_mean_gaze_x_px"] = np.nan
        feats["yoo_mean_gaze_y_px"] = np.nan
        feats["yoo_screen_valid_duration_ms"] = np.nan

    # Elapsed trial time & hit count from Phase 1 logs (where supported)
    elapsed_ms = np.nan
    if trial_meta_row:
        on = trial_meta_row.get("trial_onset_ms")
        off = trial_meta_row.get("trial_offset_ms")
        if pd.notna(on) and pd.notna(off):
            elapsed_ms = round(float(off) - float(on), 3)
    feats["yoo_elapsed_time_ms"] = elapsed_ms

    hit_count = np.nan
    if trial_responses_df is not None and not trial_responses_df.empty and "is_correct" in trial_responses_df.columns:
        corr = trial_responses_df["is_correct"].astype(str).str.lower() == "true"
        hit_count = int(corr.sum())
    feats["yoo_hit_count"] = hit_count

    return feats


def compute_wiebe_features(
    nh_fixations_ndp: list[dict[str, Any]],
    nh_saccades_ndp: list[dict[str, Any]],
    nh_fixations_dp: list[dict[str, Any]] | None = None,
    strict_replication_eligible: bool = True,
    ineligible_reason: str = "",
) -> dict[str, Any]:
    """Compute Wiebe et al. (2024) selected eye features from Nyström–Holmqvist events.

    1. Mean saccade duration (NDP): Σd_i / N
    2. Fixation duration CV (NDP & DP): SD(d_i) / mean(d_i)
    3. Saccade peak velocity CV (NDP): SD(peak_vel_i) / mean(peak_vel_i)

    If `strict_replication_eligible` is False (e.g., ordinary 30 fps webcam or missing
    NDP/DP VR blocks), values are explicitly left NaN and provenance records the reason.
    """
    if not strict_replication_eligible:
        return {
            "wiebe_strict_replication_available": False,
            "wiebe_unavailable_reason": ineligible_reason,
            "wiebe_mean_saccade_duration_ndp_ms": np.nan,
            "wiebe_fixation_duration_cv_ndp": np.nan,
            "wiebe_fixation_duration_cv_dp": np.nan,
            "wiebe_saccade_peak_velocity_cv_ndp": np.nan,
        }

    def _cv(vals: list[float]) -> float:
        arr = np.array([v for v in vals if np.isfinite(v)], dtype=float)
        if len(arr) < 2:
            return float("nan")
        mean_v = float(np.mean(arr))
        if mean_v <= 0.0:
            return float("nan")
        return round(float(np.std(arr, ddof=1) / mean_v), 5)

    sac_durs_ndp = [float(s["duration_ms"]) for s in nh_saccades_ndp if np.isfinite(s.get("duration_ms", np.nan))]
    mean_sac_dur_ndp = round(float(np.mean(sac_durs_ndp)), 3) if sac_durs_ndp else float("nan")

    fix_durs_ndp = [float(f["duration_ms"]) for f in nh_fixations_ndp if np.isfinite(f.get("duration_ms", np.nan))]
    fix_cv_ndp = _cv(fix_durs_ndp)

    fix_durs_dp = [float(f["duration_ms"]) for f in (nh_fixations_dp or []) if np.isfinite(f.get("duration_ms", np.nan))]
    fix_cv_dp = _cv(fix_durs_dp)

    peak_vels_ndp = [
        float(s["peak_angular_velocity_deg_s"])
        for s in nh_saccades_ndp
        if np.isfinite(s.get("peak_angular_velocity_deg_s", np.nan))
    ]
    peak_vel_cv_ndp = _cv(peak_vels_ndp)

    return {
        "wiebe_strict_replication_available": True,
        "wiebe_unavailable_reason": "",
        "wiebe_mean_saccade_duration_ndp_ms": mean_sac_dur_ndp,
        "wiebe_fixation_duration_cv_ndp": fix_cv_ndp,
        "wiebe_fixation_duration_cv_dp": fix_cv_dp,
        "wiebe_saccade_peak_velocity_cv_ndp": peak_vel_cv_ndp,
    }


def compute_azevedo_gaze_features(
    trial_frames_df: pd.DataFrame,
    ivt_fixations: list[dict[str, Any]],
    cfg: Phase2Config,
) -> dict[str, Any]:
    """Compute Azevedo et al. (2026) I-VT fixation stats, gaze path length, and interfixation SD."""
    feats: dict[str, Any] = {}

    # 1. I-VT Fixation count, mean duration, and CV (Section 9.3 & 10)
    n_fix = len(ivt_fixations)
    feats["azevedo_ivt_fixation_count"] = int(n_fix)
    if n_fix > 0:
        durs = np.array([float(f["duration_ms"]) for f in ivt_fixations], dtype=float)
        mean_d = float(np.mean(durs))
        feats["azevedo_ivt_fixation_mean_duration_ms"] = round(mean_d, 3)
        feats["azevedo_ivt_fixation_duration_cv"] = (
            round(float(np.std(durs, ddof=1) / mean_d), 5) if (n_fix >= 2 and mean_d > 0.0) else np.nan
        )
    else:
        feats["azevedo_ivt_fixation_mean_duration_ms"] = np.nan
        feats["azevedo_ivt_fixation_duration_cv"] = np.nan

    # 2. Gaze path length over contiguous valid segments ONLY (never bridging invalid gaps)
    # Computed in BOTH pixels and visual-angle degrees (explicitly labeled by unit)
    path_px = 0.0
    path_deg = 0.0
    has_valid_pair = False
    if not trial_frames_df.empty and "cal_gaze_valid" in trial_frames_df.columns:
        sub = trial_frames_df.sort_values("frame_timestamp_ms").reset_index(drop=True)
        ts = sub["frame_timestamp_ms"].to_numpy(dtype=float)
        valid = sub["cal_gaze_valid"].astype(bool).to_numpy()
        xpx = sub["cal_gaze_x_px"].to_numpy(dtype=float)
        ypx = sub["cal_gaze_y_px"].to_numpy(dtype=float)
        xdeg = sub["cal_gaze_x_deg"].to_numpy(dtype=float) if "cal_gaze_x_deg" in sub.columns else np.full(len(sub), np.nan)
        ydeg = sub["cal_gaze_y_deg"].to_numpy(dtype=float) if "cal_gaze_y_deg" in sub.columns else np.full(len(sub), np.nan)

        for j in range(1, len(sub)):
            if valid[j] and valid[j - 1]:
                dt = float(ts[j] - ts[j - 1])
                if 0.0 < dt <= cfg.max_frame_gap_ms:
                    if np.isfinite(xpx[j]) and np.isfinite(xpx[j - 1]) and np.isfinite(ypx[j]) and np.isfinite(ypx[j - 1]):
                        path_px += math.hypot(float(xpx[j] - xpx[j - 1]), float(ypx[j] - ypx[j - 1]))
                        has_valid_pair = True
                    if np.isfinite(xdeg[j]) and np.isfinite(xdeg[j - 1]) and np.isfinite(ydeg[j]) and np.isfinite(ydeg[j - 1]):
                        path_deg += math.hypot(float(xdeg[j] - xdeg[j - 1]), float(ydeg[j] - ydeg[j - 1]))

    feats["azevedo_gaze_path_length_px"] = round(path_px, 3) if has_valid_pair else np.nan
    feats["azevedo_gaze_path_length_deg"] = round(path_deg, 5) if has_valid_pair else np.nan

    # 3. Interfixation intervals: interval_i = start_{i+1} - end_i -> SD of intervals
    intervals: list[float] = []
    for f_prev, f_next in zip(ivt_fixations[:-1], ivt_fixations[1:]):
        gap = float(f_next["start_timestamp_ms"]) - float(f_prev["end_timestamp_ms"])
        if gap >= 0.0:
            intervals.append(gap)
    feats["azevedo_interfixation_interval_count"] = len(intervals)
    if len(intervals) >= 2:
        feats["azevedo_interfixation_interval_sd_ms"] = round(float(np.std(intervals, ddof=1)), 3)
    else:
        feats["azevedo_interfixation_interval_sd_ms"] = np.nan

    return feats
