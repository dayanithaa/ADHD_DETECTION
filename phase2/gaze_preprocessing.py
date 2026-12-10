"""Gaze calibration, visual-angle conversion, and Wiebe/Nyström–Holmqvist preprocessing.

Responsibilities:
1. Calibrate OpenFace gaze angles/vectors to 2D screen pixel coordinates & visual-angle
   degrees using Phase 1 calibration recordings and known fixation targets.
2. Validate calibration via Leave-One-Target-Out (LOTO) cross-validation error.
3. Implement the authentic Wiebe et al. (2024) / [8] preprocessing chain:
   binocular validity checks -> short-gap interpolation -> 2nd-order Savitzky-Golay
   smoothing -> eye averaging -> angular velocity & acceleration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from phase2.config import Phase2Config


def pixels_to_visual_angle_deg(
    x_px: np.ndarray,
    y_px: np.ndarray,
    screen_w: float,
    screen_h: float,
    screen_width_cm: float,
    viewing_distance_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert screen pixel coordinates to visual-angle degrees relative to screen center."""
    cm_per_px = screen_width_cm / max(1.0, float(screen_w))
    dx_cm = (x_px - (screen_w / 2.0)) * cm_per_px
    dy_cm = (y_px - (screen_h / 2.0)) * cm_per_px
    x_deg = np.degrees(np.arctan2(dx_cm, viewing_distance_cm))
    y_deg = np.degrees(np.arctan2(dy_cm, viewing_distance_cm))
    return x_deg, y_deg


def _design_matrix(df: pd.DataFrame, include_quadratic: bool = True) -> np.ndarray:
    gx = df["of_gaze_angle_x"].to_numpy(dtype=float)
    gy = df["of_gaze_angle_y"].to_numpy(dtype=float)
    rx = df["of_pose_Rx"].fillna(0.0).to_numpy(dtype=float) if "of_pose_Rx" in df.columns else np.zeros_like(gx)
    ry = df["of_pose_Ry"].fillna(0.0).to_numpy(dtype=float) if "of_pose_Ry" in df.columns else np.zeros_like(gx)
    ones = np.ones_like(gx)
    if include_quadratic:
        return np.column_stack([ones, gx, gy, gx * gx, gy * gy, gx * gy, rx, ry])
    return np.column_stack([ones, gx, gy])


def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 1e-2) -> np.ndarray:
    reg = np.eye(X.shape[1]) * alpha
    reg[0, 0] = 0.0  # Do not regularize intercept
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


@dataclass
class CalibrationModel:
    is_valid: bool
    reason: str = ""
    include_quadratic: bool = True
    coef_x: np.ndarray | None = None
    coef_y: np.ndarray | None = None
    screen_w: float = 1920.0
    screen_h: float = 1080.0
    n_targets_used: int = 0
    n_frames_used: int = 0
    train_rmse_px: float = float("nan")
    loto_cv_rmse_px: float = float("nan")
    loto_cv_rmse_deg: float = float("nan")
    per_target_errors_px: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "reason": self.reason,
            "model_type": "ridge_poly2_openface_gaze_pose" if self.include_quadratic else "ridge_linear_openface_gaze",
            "screen_w": self.screen_w,
            "screen_h": self.screen_h,
            "n_targets_used": self.n_targets_used,
            "n_frames_used": self.n_frames_used,
            "train_rmse_px": None if math.isnan(self.train_rmse_px) else round(self.train_rmse_px, 3),
            "loto_cv_rmse_px": None if math.isnan(self.loto_cv_rmse_px) else round(self.loto_cv_rmse_px, 3),
            "loto_cv_rmse_deg": None if math.isnan(self.loto_cv_rmse_deg) else round(self.loto_cv_rmse_deg, 3),
            "per_target_errors_px": {k: round(v, 3) for k, v in self.per_target_errors_px.items()},
        }


def fit_openface_calibration(
    calib_frames_df: pd.DataFrame,
    calibration_metadata: dict[str, Any],
    cfg: Phase2Config,
) -> CalibrationModel:
    """Fit and LOTO-validate OpenFace gaze-to-screen calibration from Phase 1 calibration data."""
    screen_w = float(calibration_metadata.get("screen_width", 1920))
    screen_h = float(calibration_metadata.get("screen_height", 1080))
    targets = calibration_metadata.get("targets", [])

    if calib_frames_df.empty or not targets:
        return CalibrationModel(
            is_valid=False,
            reason="Missing calibration frames or calibration target metadata.",
            screen_w=screen_w,
            screen_h=screen_h,
        )

    valid_mask = (
        calib_frames_df.get("of_gaze_valid", pd.Series(False, index=calib_frames_df.index)).astype(bool)
        & calib_frames_df["of_gaze_angle_x"].notna()
        & calib_frames_df["of_gaze_angle_y"].notna()
    )
    if "mp_blink_likely" in calib_frames_df.columns:
        valid_mask = valid_mask & (~calib_frames_df["mp_blink_likely"].astype(bool))

    df_valid = calib_frames_df[valid_mask].copy()
    if df_valid.empty:
        return CalibrationModel(
            is_valid=False,
            reason="No valid OpenFace gaze frames available during calibration video.",
            screen_w=screen_w,
            screen_h=screen_h,
        )

    # Match calibration frames to target presentation windows (trimming initial 200 ms saccade settle)
    matched_rows = []
    target_groups: dict[str, pd.DataFrame] = {}
    for tg in targets:
        on = float(tg["onset_monotonic_ms"])
        off = float(tg["offset_monotonic_ms"])
        settle_on = on + min(200.0, max(0.0, (off - on) * 0.15))
        sub = df_valid[(df_valid["frame_timestamp_ms"] >= settle_on) & (df_valid["frame_timestamp_ms"] <= off)].copy()
        if sub.empty:
            sub = df_valid[(df_valid["frame_timestamp_ms"] >= on) & (df_valid["frame_timestamp_ms"] <= off)].copy()
        if not sub.empty:
            sub["target_x"] = float(tg["screen_x"])
            sub["target_y"] = float(tg["screen_y"])
            sub["point_id"] = str(tg["point_id"])
            matched_rows.append(sub)
            target_groups[str(tg["point_id"])] = sub

    n_targets_used = len(target_groups)
    if n_targets_used < cfg.calibration_min_points:
        return CalibrationModel(
            is_valid=False,
            reason=f"Insufficient valid calibration targets ({n_targets_used} < {cfg.calibration_min_points}).",
            screen_w=screen_w,
            screen_h=screen_h,
            n_targets_used=n_targets_used,
            n_frames_used=sum(len(g) for g in target_groups.values()),
        )

    full = pd.concat(matched_rows, ignore_index=True)
    # Use quadratic polynomial only if >= 7 targets (e.g. 9-point), else linear ridge to prevent overfitting
    use_quad = n_targets_used >= 7
    X = _design_matrix(full, include_quadratic=use_quad)
    yx = full["target_x"].to_numpy(dtype=float)
    yy = full["target_y"].to_numpy(dtype=float)

    coef_x = _ridge_fit(X, yx, alpha=1e-2)
    coef_y = _ridge_fit(X, yy, alpha=1e-2)

    pred_x = X @ coef_x
    pred_y = X @ coef_y
    train_err = np.hypot(pred_x - yx, pred_y - yy)
    train_rmse = float(np.sqrt(np.mean(train_err**2)))

    # Leave-One-Target-Out (LOTO) validation across calibration targets
    loto_errors: list[float] = []
    per_target_err: dict[str, float] = {}
    for pid, hold_df in target_groups.items():
        train_df = full[full["point_id"] != pid]
        if len(train_df) < 3:
            continue
        Xt = _design_matrix(train_df, include_quadratic=use_quad)
        cx_t = _ridge_fit(Xt, train_df["target_x"].to_numpy(dtype=float), alpha=1e-2)
        cy_t = _ridge_fit(Xt, train_df["target_y"].to_numpy(dtype=float), alpha=1e-2)
        Xh = _design_matrix(hold_df, include_quadratic=use_quad)
        px_h = Xh @ cx_t
        py_h = Xh @ cy_t
        errs = np.hypot(px_h - hold_df["target_x"].to_numpy(dtype=float), py_h - hold_df["target_y"].to_numpy(dtype=float))
        per_target_err[pid] = float(np.mean(errs))
        loto_errors.extend(errs.tolist())

    loto_rmse_px = float(np.sqrt(np.mean(np.square(loto_errors)))) if loto_errors else train_rmse
    cm_per_px = cfg.screen_width_cm / max(1.0, screen_w)
    loto_rmse_deg = float(math.degrees(math.atan2(loto_rmse_px * cm_per_px, cfg.viewing_distance_cm)))

    cal_ok = bool(np.isfinite(loto_rmse_px) and loto_rmse_px <= cfg.calibration_max_rmse_px)
    reason = (
        "Calibration validated via leave-one-target-out cross-validation."
        if cal_ok
        else f"Calibration LOTO RMSE ({loto_rmse_px:.1f} px) exceeds threshold ({cfg.calibration_max_rmse_px:.1f} px)."
    )

    return CalibrationModel(
        is_valid=cal_ok,
        reason=reason,
        include_quadratic=use_quad,
        coef_x=coef_x,
        coef_y=coef_y,
        screen_w=screen_w,
        screen_h=screen_h,
        n_targets_used=n_targets_used,
        n_frames_used=len(full),
        train_rmse_px=train_rmse,
        loto_cv_rmse_px=loto_rmse_px,
        loto_cv_rmse_deg=loto_rmse_deg,
        per_target_errors_px=per_target_err,
    )


def apply_calibration_to_frames(
    df: pd.DataFrame,
    cal_model: CalibrationModel,
    cfg: Phase2Config,
) -> pd.DataFrame:
    """Project valid OpenFace gaze frames onto calibrated 2D screen coordinates & visual degrees."""
    out = df.copy()
    out["cal_gaze_valid"] = False
    out["cal_gaze_x_px"] = np.nan
    out["cal_gaze_y_px"] = np.nan
    out["cal_gaze_x_deg"] = np.nan
    out["cal_gaze_y_deg"] = np.nan

    if df.empty or not cal_model.is_valid or cal_model.coef_x is None or cal_model.coef_y is None:
        return out

    valid = (
        out["of_gaze_valid"].astype(bool)
        & out["of_gaze_angle_x"].notna()
        & out["of_gaze_angle_y"].notna()
    )
    if "mp_blink_likely" in out.columns:
        valid = valid & (~out["mp_blink_likely"].astype(bool))

    if not valid.any():
        return out

    sub = out.loc[valid]
    X = _design_matrix(sub, include_quadratic=cal_model.include_quadratic)
    px = X @ cal_model.coef_x
    py = X @ cal_model.coef_y

    # Reject implausible far-off-screen projections while keeping moderate off-screen glances
    w, h = cal_model.screen_w, cal_model.screen_h
    plausible = (
        np.isfinite(px)
        & np.isfinite(py)
        & (px >= -0.25 * w)
        & (px <= 1.25 * w)
        & (py >= -0.25 * h)
        & (py <= 1.25 * h)
    )

    valid_idx = sub.index[plausible]
    px_ok = px[plausible]
    py_ok = py[plausible]
    x_deg, y_deg = pixels_to_visual_angle_deg(
        px_ok,
        py_ok,
        screen_w=w,
        screen_h=h,
        screen_width_cm=cfg.screen_width_cm,
        viewing_distance_cm=cfg.viewing_distance_cm,
    )

    out.loc[valid_idx, "cal_gaze_valid"] = True
    out.loc[valid_idx, "cal_gaze_x_px"] = np.round(px_ok, 3)
    out.loc[valid_idx, "cal_gaze_y_px"] = np.round(py_ok, 3)
    out.loc[valid_idx, "cal_gaze_x_deg"] = np.round(x_deg, 5)
    out.loc[valid_idx, "cal_gaze_y_deg"] = np.round(y_deg, 5)
    return out


# ---------------------------------------------------------------------------
# Wiebe et al. (2024) / Nyström–Holmqvist (2010) [8] Preprocessing Chain
# ---------------------------------------------------------------------------

def _interpolate_short_gaps(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    max_gap_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate ONLY gaps strictly <= max_gap_ms; longer gaps stay NaN."""
    out_val = values.astype(float).copy()
    out_valid = valid.astype(bool).copy()
    n = len(out_val)
    i = 0
    while i < n:
        if out_valid[i]:
            i += 1
            continue
        gap_start = i
        while i < n and not out_valid[i]:
            i += 1
        gap_end = i  # first valid index after gap (or n)
        if gap_start > 0 and gap_end < n:
            left_idx = gap_start - 1
            right_idx = gap_end
            gap_dur = float(timestamps_ms[right_idx] - timestamps_ms[left_idx])
            if 0.0 < gap_dur <= max_gap_ms:
                t_gap = timestamps_ms[gap_start:gap_end]
                frac = (t_gap - timestamps_ms[left_idx]) / gap_dur
                out_val[gap_start:gap_end] = out_val[left_idx] + frac * (out_val[right_idx] - out_val[left_idx])
                out_valid[gap_start:gap_end] = True
    out_val[~out_valid] = np.nan
    return out_val, out_valid


def _savgol_contiguous(
    values: np.ndarray,
    valid: np.ndarray,
    window_length: int,
    polyorder: int = 2,
) -> np.ndarray:
    """Apply 2nd-order Savitzky-Golay filter independently on each contiguous valid segment."""
    out = values.astype(float).copy()
    n = len(out)
    i = 0
    while i < n:
        if not valid[i]:
            out[i] = np.nan
            i += 1
            continue
        start = i
        while i < n and valid[i]:
            i += 1
        seg = out[start:i]
        seg_len = len(seg)
        w = min(window_length, seg_len if seg_len % 2 == 1 else seg_len - 1)
        if w >= polyorder + 1 and w >= 3:
            out[start:i] = savgol_filter(seg, window_length=w, polyorder=polyorder)
    return out


def preprocess_wiebe_binocular_gaze(
    timestamps_ms: np.ndarray,
    left_x_deg: np.ndarray,
    left_y_deg: np.ndarray,
    left_valid: np.ndarray,
    right_x_deg: np.ndarray,
    right_y_deg: np.ndarray,
    right_valid: np.ndarray,
    cfg: Phase2Config,
) -> dict[str, Any]:
    """Execute the exact Wiebe et al. (2024) / [8] binocular gaze preprocessing chain.

    Sequence retained strictly:
    1. Binocular validity checks
    2. Short-gap interpolation (<= max_interp_gap_ms)
    3. Second-order Savitzky-Golay smoothing per eye
    4. Eye averaging
    5. Angular velocity (deg/s) and angular acceleration (deg/s^2)
    """
    ts = np.asarray(timestamps_ms, dtype=float)
    n = len(ts)
    if n < 3:
        return {
            "valid": np.zeros(n, dtype=bool),
            "x_deg": np.full(n, np.nan),
            "y_deg": np.full(n, np.nan),
            "velocity_deg_s": np.full(n, np.nan),
            "acceleration_deg_s2": np.full(n, np.nan),
            "sampling_hz": 0.0,
            "savgol_window_samples": 0,
        }

    dts = np.diff(ts)
    pos_dts = dts[dts > 0]
    median_dt_ms = float(np.median(pos_dts)) if len(pos_dts) else 33.33
    sampling_hz = 1000.0 / median_dt_ms if median_dt_ms > 0 else 0.0

    # Step 1: Binocular validity checks
    l_ok = np.asarray(left_valid, dtype=bool) & np.isfinite(left_x_deg) & np.isfinite(left_y_deg)
    r_ok = np.asarray(right_valid, dtype=bool) & np.isfinite(right_x_deg) & np.isfinite(right_y_deg)

    # Step 2: Short-gap interpolation independently per eye
    lx_i, l_ok_i = _interpolate_short_gaps(ts, np.asarray(left_x_deg, dtype=float), l_ok, cfg.wiebe_max_interp_gap_ms)
    ly_i, _ = _interpolate_short_gaps(ts, np.asarray(left_y_deg, dtype=float), l_ok, cfg.wiebe_max_interp_gap_ms)
    rx_i, r_ok_i = _interpolate_short_gaps(ts, np.asarray(right_x_deg, dtype=float), r_ok, cfg.wiebe_max_interp_gap_ms)
    ry_i, _ = _interpolate_short_gaps(ts, np.asarray(right_y_deg, dtype=float), r_ok, cfg.wiebe_max_interp_gap_ms)

    # Step 3: Second-order Savitzky-Golay smoothing
    win = int(round((cfg.wiebe_savgol_window_ms / 1000.0) * sampling_hz))
    if win % 2 == 0:
        win += 1
    win = max(3, win)

    lx_s = _savgol_contiguous(lx_i, l_ok_i, window_length=win, polyorder=cfg.wiebe_savgol_polyorder)
    ly_s = _savgol_contiguous(ly_i, l_ok_i, window_length=win, polyorder=cfg.wiebe_savgol_polyorder)
    rx_s = _savgol_contiguous(rx_i, r_ok_i, window_length=win, polyorder=cfg.wiebe_savgol_polyorder)
    ry_s = _savgol_contiguous(ry_i, r_ok_i, window_length=win, polyorder=cfg.wiebe_savgol_polyorder)

    # Step 4: Averaging of the two eyes (strict binocular validity)
    bino_valid = l_ok_i & r_ok_i & np.isfinite(lx_s) & np.isfinite(ly_s) & np.isfinite(rx_s) & np.isfinite(ry_s)
    avg_x = np.full(n, np.nan, dtype=float)
    avg_y = np.full(n, np.nan, dtype=float)
    avg_x[bino_valid] = 0.5 * (lx_s[bino_valid] + rx_s[bino_valid])
    avg_y[bino_valid] = 0.5 * (ly_s[bino_valid] + ry_s[bino_valid])

    # Step 5: Angular velocity (deg/s) and acceleration (deg/s^2) over contiguous valid segments
    vel = np.full(n, np.nan, dtype=float)
    acc = np.full(n, np.nan, dtype=float)
    for k in range(1, n):
        if bino_valid[k] and bino_valid[k - 1]:
            dt_s = (ts[k] - ts[k - 1]) / 1000.0
            if 0.0 < dt_s <= (cfg.max_frame_gap_ms / 1000.0):
                dist_deg = math.hypot(avg_x[k] - avg_x[k - 1], avg_y[k] - avg_y[k - 1])
                vel[k] = dist_deg / dt_s

    for k in range(2, n):
        if np.isfinite(vel[k]) and np.isfinite(vel[k - 1]):
            dt_s = (ts[k] - ts[k - 1]) / 1000.0
            if 0.0 < dt_s <= (cfg.max_frame_gap_ms / 1000.0):
                acc[k] = abs(vel[k] - vel[k - 1]) / dt_s

    return {
        "valid": bino_valid,
        "x_deg": avg_x,
        "y_deg": avg_y,
        "velocity_deg_s": vel,
        "acceleration_deg_s2": acc,
        "sampling_hz": round(sampling_hz, 3),
        "savgol_window_samples": win,
    }
