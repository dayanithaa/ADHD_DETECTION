"""Data quality and validation engine implementing all 12 mandatory Section 10 checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phase2.config import PHASE1_TASKS, Phase2Config


def run_quality_control(
    participant_id: str,
    session_id: str,
    missing_inputs: list[str],
    sync_reports: dict[str, dict[str, Any]],
    calibration_info: dict[str, Any],
    model_status: dict[str, Any],
    frame_df: pd.DataFrame,
    fixation_df: pd.DataFrame,
    saccade_df: pd.DataFrame,
    trial_df: pd.DataFrame,
    cfg: Phase2Config,
) -> dict[str, Any]:
    """Execute all 12 Phase 2 data-quality checks and return a structured audit report."""
    checks: dict[str, Any] = {}

    # 1. Missing video frames
    missing_frame_tasks = []
    for tid, srep in sync_reports.items():
        if srep.get("decoded_video_frames", 0) == 0:
            missing_frame_tasks.append(tid)
        elif (
            srep.get("logged_frame_timestamps", 0) > 0
            and abs(srep["decoded_video_frames"] - srep["logged_frame_timestamps"]) > 5
        ):
            missing_frame_tasks.append(
                f"{tid}(decoded={srep['decoded_video_frames']},logged={srep['logged_frame_timestamps']})"
            )
    checks["1_missing_video_frames"] = {
        "passed": len(missing_frame_tasks) == 0 and len(missing_inputs) == 0,
        "missing_inputs": missing_inputs,
        "flagged_tasks": missing_frame_tasks,
    }

    # 2. Missing timestamps
    missing_ts_count = int(frame_df["frame_timestamp_ms"].isna().sum()) if ("frame_timestamp_ms" in frame_df.columns and not frame_df.empty) else 0
    non_mono_tasks = []
    if not frame_df.empty and {"task_id", "frame_timestamp_ms"}.issubset(frame_df.columns):
        for tid, g in frame_df.groupby("task_id"):
            ts = g["frame_timestamp_ms"].dropna().to_numpy(dtype=float)
            if len(ts) >= 2 and np.any(np.diff(ts) <= 0):
                non_mono_tasks.append(str(tid))
    checks["2_missing_timestamps"] = {
        "passed": missing_ts_count == 0 and len(non_mono_tasks) == 0,
        "missing_timestamp_rows": missing_ts_count,
        "non_monotonic_tasks": non_mono_tasks,
    }

    # 3. Invalid face tracking
    total_frames = int(len(frame_df))
    valid_face_frames = int(frame_df["mp_face_valid"].astype(bool).sum()) if ("mp_face_valid" in frame_df.columns and total_frames > 0) else 0
    face_valid_ratio = round(valid_face_frames / total_frames, 5) if total_frames > 0 else 0.0
    checks["3_invalid_face_tracking"] = {
        "passed": face_valid_ratio >= cfg.min_valid_observation_ratio,
        "total_frames": total_frames,
        "valid_face_frames": valid_face_frames,
        "invalid_face_frames": total_frames - valid_face_frames,
        "valid_face_ratio": face_valid_ratio,
    }

    # 4. Invalid gaze tracking
    valid_gaze_frames = int(frame_df["cal_gaze_valid"].astype(bool).sum()) if ("cal_gaze_valid" in frame_df.columns and total_frames > 0) else 0
    gaze_valid_ratio = round(valid_gaze_frames / total_frames, 5) if total_frames > 0 else 0.0
    checks["4_invalid_gaze_tracking"] = {
        "passed": gaze_valid_ratio >= cfg.min_valid_observation_ratio,
        "openface_available": bool(model_status.get("openface_available", False)),
        "valid_gaze_frames": valid_gaze_frames,
        "invalid_gaze_frames": total_frames - valid_gaze_frames,
        "valid_gaze_ratio": gaze_valid_ratio,
    }

    # 5. Failed calibration
    cal_valid = bool(calibration_info.get("is_valid", False))
    checks["5_failed_calibration"] = {
        "passed": cal_valid,
        "calibration_summary": calibration_info,
    }

    # 6. Insufficient valid observation time
    low_obs_trials = []
    if not trial_df.empty:
        for _, r in trial_df.iterrows():
            vg = float(r.get("valid_gaze_ratio", 0.0)) if pd.notna(r.get("valid_gaze_ratio")) else 0.0
            vf = float(r.get("valid_face_ratio", 0.0)) if pd.notna(r.get("valid_face_ratio")) else 0.0
            if vg < cfg.min_valid_observation_ratio and vf < cfg.min_valid_observation_ratio:
                low_obs_trials.append(f"{r['task_id']}:{r['trial_id']}")
    checks["6_insufficient_valid_observation_time"] = {
        "passed": len(low_obs_trials) == 0,
        "flagged_trial_count": len(low_obs_trials),
        "sample_flagged_trials": low_obs_trials[:20],
    }

    # 7. Invalid fixation durations
    invalid_fix = 0
    if not fixation_df.empty and {"detector_name", "duration_ms"}.issubset(fixation_df.columns):
        for _, r in fixation_df.iterrows():
            dur = float(r["duration_ms"]) if pd.notna(r["duration_ms"]) else -1.0
            det = str(r["detector_name"])
            if dur <= 0:
                invalid_fix += 1
            elif det == "yoo_spatial_clustering_inspired" and dur <= cfg.yoo_min_fixation_duration_ms:
                invalid_fix += 1
            elif det == "azevedo_ivt" and dur < cfg.azevedo_min_fixation_duration_ms:
                invalid_fix += 1
    checks["7_invalid_fixation_durations"] = {
        "passed": invalid_fix == 0,
        "total_fixations": int(len(fixation_df)),
        "invalid_fixation_count": invalid_fix,
    }

    # 8. Invalid saccade durations
    invalid_sac = 0
    if not saccade_df.empty and "duration_ms" in saccade_df.columns:
        durs = pd.to_numeric(saccade_df["duration_ms"], errors="coerce")
        invalid_sac = int(((durs.isna()) | (durs <= 0) | (durs > 1000.0)).sum())
    checks["8_invalid_saccade_durations"] = {
        "passed": invalid_sac == 0,
        "total_saccades": int(len(saccade_df)),
        "invalid_saccade_count": invalid_sac,
    }

    # 9. Zero denominators (e.g., negative-to-positive ratio with 0 positive face fixations)
    zero_denom_trials = []
    if not trial_df.empty and "negative_to_positive_zero_denominator" in trial_df.columns:
        zd = trial_df[trial_df["negative_to_positive_zero_denominator"] == True]  # noqa: E712
        zero_denom_trials = [f"{r['task_id']}:{r['trial_id']}" for _, r in zd.iterrows()]
    checks["9_zero_denominators"] = {
        "passed": len(zero_denom_trials) == 0,
        "zero_denominator_count": len(zero_denom_trials),
        "flagged_trials": zero_denom_trials[:20],
        "handling": "Explicitly preserved as NaN; never silently divided by zero or imputed.",
    }

    # 10. Missing emotion predictions (evaluated on tasks mapped to emotion duration, or all tasks if enabled)
    from phase2.config import TASK_FEATURE_MAP

    em_tasks = (
        PHASE1_TASKS
        if cfg.run_emonet_all_tasks
        else [t for t in PHASE1_TASKS if TASK_FEATURE_MAP.get(t, {}).get("extract_emotion_duration")]
    )
    em_scope = frame_df[frame_df["task_id"].isin(em_tasks)] if (not frame_df.empty and "task_id" in frame_df.columns) else frame_df
    em_scope_valid_faces = int(em_scope["mp_face_valid"].astype(bool).sum()) if ("mp_face_valid" in em_scope.columns and not em_scope.empty) else 0
    valid_emonet_frames = int(em_scope["emonet_valid"].astype(bool).sum()) if ("emonet_valid" in em_scope.columns and not em_scope.empty) else 0
    checks["10_missing_emotion_predictions"] = {
        "passed": valid_emonet_frames > 0 and valid_emonet_frames >= int(em_scope_valid_faces * 0.9),
        "emonet_available": bool(model_status.get("emonet_available", False)),
        "evaluated_tasks": em_tasks,
        "valid_face_frames_in_scope": em_scope_valid_faces,
        "valid_emonet_frames": valid_emonet_frames,
        "missing_emotion_frames_on_valid_faces": max(0, em_scope_valid_faces - valid_emonet_frames),
    }

    # 11. Incorrect task/trial assignments
    invalid_task_rows = 0
    if not frame_df.empty and "task_id" in frame_df.columns:
        allowed = set(["calibration"] + PHASE1_TASKS)
        invalid_task_rows = int((~frame_df["task_id"].isin(allowed)).sum())
    unassigned_trial_frames = 0
    if not frame_df.empty and {"task_id", "trial_id"}.issubset(frame_df.columns):
        task_only = frame_df[frame_df["task_id"].isin(PHASE1_TASKS)]
        unassigned_trial_frames = int((task_only["trial_id"] == "INTER_TRIAL").sum())
    checks["11_incorrect_task_trial_assignments"] = {
        "passed": invalid_task_rows == 0,
        "invalid_task_id_rows": invalid_task_rows,
        "inter_trial_frames_count": unassigned_trial_frames,
    }

    # 12. Unsynchronized event logs
    unsynced_tasks = [tid for tid, srep in sync_reports.items() if not srep.get("timestamp_sync_ok", False)]
    checks["12_unsynchronized_event_logs"] = {
        "passed": len(unsynced_tasks) == 0,
        "unsynchronized_tasks": unsynced_tasks,
        "per_task_sync": sync_reports,
    }

    n_passed = sum(1 for c in checks.values() if c["passed"])
    return {
        "participant_id": participant_id,
        "session_id": session_id,
        "overall_passed_checks": n_passed,
        "total_checks": len(checks),
        "model_status": model_status,
        "checks": checks,
    }
