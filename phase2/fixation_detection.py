"""Three strictly separate paper-aligned fixation & gaze event detectors.

Detectors are NEVER merged or cross-substituted:
1. `detect_yoo_spatial_fixations` — Yoo et al. (2024) spatial clustering (>70 ms, Yoo-inspired)
2. `detect_wiebe_nh_events`       — Wiebe et al. (2024) / Nyström–Holmqvist (2010) adaptive median-based detector
3. `detect_azevedo_ivt_events`    — Azevedo et al. (2026) velocity-based I-VT (>=100 ms)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from phase2.config import Phase2Config
from phase2.gaze_preprocessing import preprocess_wiebe_binocular_gaze


def _mean_unit_vector(df_slice: pd.DataFrame, cal_x_deg: np.ndarray, cal_y_deg: np.ndarray) -> tuple[float, float, float]:
    """Return unit 3D gaze direction vector from OpenFace unit vectors or visual-angle fallback."""
    if {"of_gaze_unit_x", "of_gaze_unit_y", "of_gaze_unit_z"}.issubset(df_slice.columns):
        ux = df_slice["of_gaze_unit_x"].to_numpy(dtype=float)
        uy = df_slice["of_gaze_unit_y"].to_numpy(dtype=float)
        uz = df_slice["of_gaze_unit_z"].to_numpy(dtype=float)
        ok = np.isfinite(ux) & np.isfinite(uy) & np.isfinite(uz)
        if ok.any():
            v = np.array([float(np.mean(ux[ok])), float(np.mean(uy[ok])), float(np.mean(uz[ok]))], dtype=float)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                u = v / nrm
                return (round(float(u[0]), 6), round(float(u[1]), 6), round(float(u[2]), 6))

    # Standard geometric unit vector from visual-angle coordinates (x_deg, y_deg) on z=-1 plane
    mx = float(np.nanmean(cal_x_deg)) if np.isfinite(cal_x_deg).any() else 0.0
    my = float(np.nanmean(cal_y_deg)) if np.isfinite(cal_y_deg).any() else 0.0
    v = np.array([math.tan(math.radians(mx)), math.tan(math.radians(my)), -1.0], dtype=float)
    u = v / float(np.linalg.norm(v))
    return (round(float(u[0]), 6), round(float(u[1]), 6), round(float(u[2]), 6))


# ---------------------------------------------------------------------------
# A. Yoo et al. (2024): Spatial Clustering (>70 ms, Yoo-inspired)
# ---------------------------------------------------------------------------

def detect_yoo_spatial_fixations(
    df: pd.DataFrame,
    cfg: Phase2Config,
    participant_id: str,
    task_id: str,
    trial_id: str,
) -> list[dict[str, Any]]:
    """Detect Yoo-inspired spatially clustered fixations lasting strictly > 70 ms.

    Yoo et al. (2024) defines a fixation as a cluster of spatially close gaze points
    with temporal interval > 70 ms, without disclosing the numeric spatial distance
    threshold. `cfg.yoo_spatial_threshold_px` is recorded explicitly as an
    implementation-specific parameter.
    """
    if df.empty or "cal_gaze_valid" not in df.columns:
        return []

    sub = df.sort_values("frame_timestamp_ms").reset_index(drop=True)
    ts = sub["frame_timestamp_ms"].to_numpy(dtype=float)
    xs = sub["cal_gaze_x_px"].to_numpy(dtype=float)
    ys = sub["cal_gaze_y_px"].to_numpy(dtype=float)
    xdeg = sub["cal_gaze_x_deg"].to_numpy(dtype=float) if "cal_gaze_x_deg" in sub.columns else np.full(len(sub), np.nan)
    ydeg = sub["cal_gaze_y_deg"].to_numpy(dtype=float) if "cal_gaze_y_deg" in sub.columns else np.full(len(sub), np.nan)
    valid = sub["cal_gaze_valid"].astype(bool).to_numpy() & np.isfinite(xs) & np.isfinite(ys)

    fixations: list[dict[str, Any]] = []
    cluster_indices: list[int] = []

    def _flush_cluster(indices: list[int]) -> None:
        if len(indices) < 2:
            return
        start_ms = float(ts[indices[0]])
        end_ms = float(ts[indices[-1]])
        dur_ms = end_ms - start_ms
        # Yoo et al. (2024): strictly longer than 70 ms
        if dur_ms > cfg.yoo_min_fixation_duration_ms:
            sl = sub.iloc[indices]
            ux, uy, uz = _mean_unit_vector(sl, xdeg[indices], ydeg[indices])
            fixations.append(
                {
                    "participant_id": participant_id,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "detector_name": "yoo_spatial_clustering_inspired",
                    "start_timestamp_ms": round(start_ms, 3),
                    "end_timestamp_ms": round(end_ms, 3),
                    "duration_ms": round(dur_ms, 3),
                    "mean_x_px": round(float(np.mean(xs[indices])), 3),
                    "mean_y_px": round(float(np.mean(ys[indices])), 3),
                    "mean_x_deg": round(float(np.nanmean(xdeg[indices])), 5) if np.isfinite(xdeg[indices]).any() else np.nan,
                    "mean_y_deg": round(float(np.nanmean(ydeg[indices])), 5) if np.isfinite(ydeg[indices]).any() else np.nan,
                    "unit_gaze_x": ux,
                    "unit_gaze_y": uy,
                    "unit_gaze_z": uz,
                    "n_samples": len(indices),
                    "start_idx": indices[0],
                    "end_idx": indices[-1],
                    "aoi": "",
                    "validity_status": "valid",
                    "implementation_params": f"min_dur>{cfg.yoo_min_fixation_duration_ms}ms;spatial_thresh={cfg.yoo_spatial_threshold_px}px",
                }
            )

    for i in range(len(sub)):
        if not valid[i]:
            _flush_cluster(cluster_indices)
            cluster_indices = []
            continue

        if not cluster_indices:
            cluster_indices = [i]
            continue

        dt = float(ts[i] - ts[cluster_indices[-1]])
        if dt <= 0.0 or dt > cfg.yoo_max_sample_gap_ms:
            _flush_cluster(cluster_indices)
            cluster_indices = [i]
            continue

        cx = float(np.mean(xs[cluster_indices]))
        cy = float(np.mean(ys[cluster_indices]))
        dist = math.hypot(float(xs[i]) - cx, float(ys[i]) - cy)
        if dist <= cfg.yoo_spatial_threshold_px:
            cluster_indices.append(i)
        else:
            _flush_cluster(cluster_indices)
            cluster_indices = [i]

    _flush_cluster(cluster_indices)
    return fixations


# ---------------------------------------------------------------------------
# B. Wiebe et al. (2024) / Nyström–Holmqvist (2010): Adaptive Median-Based Detector
# ---------------------------------------------------------------------------

def detect_wiebe_nh_events(
    timestamps_ms: np.ndarray,
    left_x_deg: np.ndarray,
    left_y_deg: np.ndarray,
    left_valid: np.ndarray,
    right_x_deg: np.ndarray,
    right_y_deg: np.ndarray,
    right_valid: np.ndarray,
    cfg: Phase2Config,
    participant_id: str,
    task_id: str,
    trial_id: str,
    screen_w: float = 1920.0,
    screen_h: float = 1080.0,
) -> dict[str, Any]:
    """Run authentic Wiebe et al. (2024) / Nyström–Holmqvist (2010) median-based event detection.

    Uses the full preprocessing chain from `preprocess_wiebe_binocular_gaze`, then
    iteratively estimates robust median + MAD velocity thresholds:
      PT = median(v_sub) + 6 * (1.4826 * MAD(v_sub))
      ST = median(v_sub) + 3 * (1.4826 * MAD(v_sub))
    """
    prep = preprocess_wiebe_binocular_gaze(
        timestamps_ms=timestamps_ms,
        left_x_deg=left_x_deg,
        left_y_deg=left_y_deg,
        left_valid=left_valid,
        right_x_deg=right_x_deg,
        right_y_deg=right_y_deg,
        right_valid=right_valid,
        cfg=cfg,
    )

    ts = np.asarray(timestamps_ms, dtype=float)
    valid = prep["valid"]
    x_deg = prep["x_deg"]
    y_deg = prep["y_deg"]
    vel = prep["velocity_deg_s"]
    n = len(ts)

    finite_vel = vel[np.isfinite(vel)]
    if len(finite_vel) < 5:
        return {
            "fixations": [],
            "saccades": [],
            "peak_threshold_deg_s": float("nan"),
            "onset_threshold_deg_s": float("nan"),
            "sampling_hz": prep["sampling_hz"],
            "savgol_window_samples": prep["savgol_window_samples"],
        }

    # Iterative robust median-based threshold convergence (NH2010 + Wiebe [8] median variant)
    pt = float(cfg.wiebe_nh_initial_peak_vel_deg_s)
    med = float(np.median(finite_vel))
    mad_sigma = float(1.4826 * np.median(np.abs(finite_vel - med)))

    for _ in range(25):
        sub_v = finite_vel[finite_vel < pt]
        if len(sub_v) < 3:
            break
        med = float(np.median(sub_v))
        mad_sigma = float(1.4826 * np.median(np.abs(sub_v - med)))
        # Prevent degenerate zero MAD on noiseless synthetic signals
        effective_sigma = max(mad_sigma, 1.0)
        new_pt = med + cfg.wiebe_nh_peak_factor * effective_sigma
        if abs(new_pt - pt) < 1.0:
            pt = new_pt
            break
        pt = new_pt

    effective_sigma = max(mad_sigma, 1.0)
    st = med + cfg.wiebe_nh_onset_factor * effective_sigma
    pt = max(pt, st + 5.0)

    # Identify saccade peaks (>= PT) and expand onset/offset to <= ST
    is_saccade = np.zeros(n, dtype=bool)
    saccades: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if not np.isfinite(vel[i]) or vel[i] < pt:
            i += 1
            continue
        peak_start = i
        while i < n and np.isfinite(vel[i]) and vel[i] >= pt:
            i += 1
        peak_end = i - 1

        # Expand backward to onset (<= ST)
        onset = peak_start
        while onset > 0 and np.isfinite(vel[onset - 1]) and vel[onset - 1] > st:
            onset -= 1
        if onset > 0 and valid[onset - 1] and (ts[onset] - ts[onset - 1]) <= cfg.max_frame_gap_ms:
            onset -= 1

        # Expand forward to offset (<= ST)
        offset = peak_end
        while offset + 1 < n and np.isfinite(vel[offset + 1]) and vel[offset + 1] > st:
            offset += 1

        dur_ms = float(ts[offset] - ts[onset])
        if dur_ms >= cfg.wiebe_min_saccade_duration_ms:
            is_saccade[onset : offset + 1] = True
            seg_vel = vel[onset : offset + 1]
            peak_vel = float(np.nanmax(seg_vel)) if np.isfinite(seg_vel).any() else float("nan")
            amp_deg = math.hypot(float(x_deg[offset] - x_deg[onset]), float(y_deg[offset] - y_deg[onset]))
            saccades.append(
                {
                    "participant_id": participant_id,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "detector_name": "wiebe_nystrom_holmqvist",
                    "start_timestamp_ms": round(float(ts[onset]), 3),
                    "end_timestamp_ms": round(float(ts[offset]), 3),
                    "duration_ms": round(dur_ms, 3),
                    "start_x_deg": round(float(x_deg[onset]), 5),
                    "start_y_deg": round(float(y_deg[onset]), 5),
                    "end_x_deg": round(float(x_deg[offset]), 5),
                    "end_y_deg": round(float(y_deg[offset]), 5),
                    "angular_displacement_deg": round(amp_deg, 5),
                    "peak_angular_velocity_deg_s": round(peak_vel, 3),
                    "validity_status": "valid",
                }
            )
        i = max(i, offset + 1)

    # Identify fixations (contiguous valid non-saccade intervals >= min fixation duration)
    fixations: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if not valid[i] or is_saccade[i]:
            i += 1
            continue
        start = i
        i += 1
        while (
            i < n
            and valid[i]
            and not is_saccade[i]
            and (ts[i] - ts[i - 1]) <= cfg.max_frame_gap_ms
        ):
            i += 1
        end = i - 1
        dur_ms = float(ts[end] - ts[start])
        if end > start and dur_ms >= cfg.wiebe_min_fixation_duration_ms:
            mx_deg = float(np.mean(x_deg[start : end + 1]))
            my_deg = float(np.mean(y_deg[start : end + 1]))
            fixations.append(
                {
                    "participant_id": participant_id,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "detector_name": "wiebe_nystrom_holmqvist",
                    "start_timestamp_ms": round(float(ts[start]), 3),
                    "end_timestamp_ms": round(float(ts[end]), 3),
                    "duration_ms": round(dur_ms, 3),
                    "mean_x_px": np.nan,
                    "mean_y_px": np.nan,
                    "mean_x_deg": round(mx_deg, 5),
                    "mean_y_deg": round(my_deg, 5),
                    "n_samples": end - start + 1,
                    "aoi": "",
                    "validity_status": "valid",
                    "implementation_params": f"NH_PT={pt:.2f}deg/s;ST={st:.2f}deg/s;savgol_win={prep['savgol_window_samples']}",
                }
            )

    return {
        "fixations": fixations,
        "saccades": saccades,
        "peak_threshold_deg_s": round(pt, 3),
        "onset_threshold_deg_s": round(st, 3),
        "sampling_hz": prep["sampling_hz"],
        "savgol_window_samples": prep["savgol_window_samples"],
    }


# ---------------------------------------------------------------------------
# C. Azevedo et al. (2026): Velocity-Based I-VT Fixation Classification (>=100 ms)
# ---------------------------------------------------------------------------

def detect_azevedo_ivt_events(
    df: pd.DataFrame,
    cfg: Phase2Config,
    participant_id: str,
    task_id: str,
    trial_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect Azevedo-style I-VT fixations (>=100 ms) and saccadic segments.

    Paper specifies velocity-based I-VT with 100 ms minimum fixation duration
    (originally Tobii 4C at 90 Hz) and omits the numeric velocity threshold.
    `cfg.azevedo_ivt_velocity_threshold_deg_s` is explicitly logged as an
    implementation-specific parameter.
    """
    if df.empty or "cal_gaze_valid" not in df.columns:
        return [], []

    sub = df.sort_values("frame_timestamp_ms").reset_index(drop=True)
    n = len(sub)
    if n < 2:
        return [], []

    ts = sub["frame_timestamp_ms"].to_numpy(dtype=float)
    xs_px = sub["cal_gaze_x_px"].to_numpy(dtype=float)
    ys_px = sub["cal_gaze_y_px"].to_numpy(dtype=float)
    xs_deg = sub["cal_gaze_x_deg"].to_numpy(dtype=float) if "cal_gaze_x_deg" in sub.columns else np.full(n, np.nan)
    ys_deg = sub["cal_gaze_y_deg"].to_numpy(dtype=float) if "cal_gaze_y_deg" in sub.columns else np.full(n, np.nan)
    valid = sub["cal_gaze_valid"].astype(bool).to_numpy() & np.isfinite(xs_px) & np.isfinite(ys_px)

    use_deg = bool(np.isfinite(xs_deg[valid]).all() and np.isfinite(ys_deg[valid]).all()) if valid.any() else False
    vel_thresh = cfg.azevedo_ivt_velocity_threshold_deg_s if use_deg else cfg.azevedo_ivt_velocity_threshold_px_s
    vel_unit = "deg/s" if use_deg else "px/s"

    # Compute sample-to-sample velocity using actual timestamps (never bridging invalid gaps)
    vel = np.full(n, np.nan, dtype=float)
    labels = np.full(n, "invalid", dtype=object)

    for i in range(1, n):
        if valid[i] and valid[i - 1]:
            dt_ms = float(ts[i] - ts[i - 1])
            if 0.0 < dt_ms <= cfg.azevedo_max_sample_gap_ms:
                dt_s = dt_ms / 1000.0
                if use_deg:
                    dist = math.hypot(float(xs_deg[i] - xs_deg[i - 1]), float(ys_deg[i] - ys_deg[i - 1]))
                else:
                    dist = math.hypot(float(xs_px[i] - xs_px[i - 1]), float(ys_px[i] - ys_px[i - 1]))
                v = dist / dt_s
                vel[i] = v
                lbl = "fixation" if v <= vel_thresh else "saccade"
                labels[i] = lbl
                if labels[i - 1] == "invalid":
                    labels[i - 1] = lbl

    fixations: list[dict[str, Any]] = []
    saccades: list[dict[str, Any]] = []

    i = 0
    while i < n:
        lbl = labels[i]
        if lbl == "invalid":
            i += 1
            continue
        start = i
        i += 1
        while i < n and labels[i] == lbl and (ts[i] - ts[i - 1]) <= cfg.azevedo_max_sample_gap_ms:
            i += 1
        end = i - 1
        dur_ms = float(ts[end] - ts[start])

        if lbl == "fixation" and end > start and dur_ms >= cfg.azevedo_min_fixation_duration_ms:
            fixations.append(
                {
                    "participant_id": participant_id,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "detector_name": "azevedo_ivt",
                    "start_timestamp_ms": round(float(ts[start]), 3),
                    "end_timestamp_ms": round(float(ts[end]), 3),
                    "duration_ms": round(dur_ms, 3),
                    "mean_x_px": round(float(np.mean(xs_px[start : end + 1])), 3),
                    "mean_y_px": round(float(np.mean(ys_px[start : end + 1])), 3),
                    "mean_x_deg": round(float(np.nanmean(xs_deg[start : end + 1])), 5) if use_deg else np.nan,
                    "mean_y_deg": round(float(np.nanmean(ys_deg[start : end + 1])), 5) if use_deg else np.nan,
                    "n_samples": end - start + 1,
                    "aoi": "",
                    "validity_status": "valid",
                    "implementation_params": f"min_dur>={cfg.azevedo_min_fixation_duration_ms}ms;ivt_thresh={vel_thresh}{vel_unit}",
                }
            )
        elif lbl == "saccade":
            sac_start = max(0, start - 1) if (start > 0 and valid[start - 1] and (ts[start] - ts[start - 1]) <= cfg.azevedo_max_sample_gap_ms) else start
            sac_dur_ms = float(ts[end] - ts[sac_start])
            if end > sac_start and sac_dur_ms > 0.0:
                seg_v = vel[start : end + 1]
                peak_v = float(np.nanmax(seg_v)) if np.isfinite(seg_v).any() else float("nan")
                amp = (
                    math.hypot(float(xs_deg[end] - xs_deg[sac_start]), float(ys_deg[end] - ys_deg[sac_start]))
                    if use_deg
                    else float("nan")
                )
                saccades.append(
                    {
                        "participant_id": participant_id,
                        "task_id": task_id,
                        "trial_id": trial_id,
                        "detector_name": "azevedo_ivt",
                        "start_timestamp_ms": round(float(ts[sac_start]), 3),
                        "end_timestamp_ms": round(float(ts[end]), 3),
                        "duration_ms": round(sac_dur_ms, 3),
                        "angular_displacement_deg": round(amp, 5) if not math.isnan(amp) else np.nan,
                        "peak_angular_velocity_deg_s": round(peak_v, 3) if (use_deg and not math.isnan(peak_v)) else np.nan,
                        "validity_status": "valid",
                    }
                )

    return fixations, saccades
