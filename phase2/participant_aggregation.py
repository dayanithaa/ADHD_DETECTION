"""Participant-level aggregation and complete feature provenance report (`feature_extraction_report.csv`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phase2.config import (
    AZEVEDO_TARGET_EMOTIONS,
    EXCLUDED_UNDERSPECIFIED_METRICS,
    PHASE1_TASKS,
    Phase2Config,
    TASK_FEATURE_MAP,
)

# Columns in trial_level_features that are identifiers/metadata rather than aggregated numeric features
_NON_FEATURE_COLS = {
    "participant_id",
    "session_id",
    "task_id",
    "trial_id",
    "trial_index",
    "condition",
    "target_location",
    "trial_completion_status",
    "primary_source_paper",
    "wiebe_strict_replication_available",
    "negative_to_positive_zero_denominator",
}


def aggregate_participant_features(
    participant_id: str,
    session_id: str,
    trial_df: pd.DataFrame,
    calibration_info: dict[str, Any],
    model_status: dict[str, Any],
) -> pd.DataFrame:
    """Aggregate trial-level features to participant-level mean & SD separately per task.

    Never pools incompatible tasks or event detectors into one blended statistic.
    Preserves missing-data indicators, condition-specific summaries where applicable,
    and provenance columns.
    """
    rows: list[dict[str, Any]] = []

    if trial_df.empty:
        return pd.DataFrame(
            [
                {
                    "participant_id": participant_id,
                    "session_id": session_id,
                    "task_id": "NONE",
                    "condition_group": "all",
                    "n_trials_total": 0,
                    "n_trials_valid_gaze": 0,
                    "n_trials_valid_face": 0,
                    "missing_data_indicator": True,
                    "calibration_valid": bool(calibration_info.get("is_valid", False)),
                    "feature_provenance": "No trial-level data available",
                }
            ]
        )

    for task_id in PHASE1_TASKS:
        tdf = trial_df[trial_df["task_id"] == task_id]
        if tdf.empty:
            rows.append(
                {
                    "participant_id": participant_id,
                    "session_id": session_id,
                    "task_id": task_id,
                    "condition_group": "all",
                    "n_trials_total": 0,
                    "n_trials_valid_gaze": 0,
                    "n_trials_valid_face": 0,
                    "missing_data_indicator": True,
                    "calibration_valid": bool(calibration_info.get("is_valid", False)),
                    "feature_provenance": f"{TASK_FEATURE_MAP[task_id]['primary_paper']} | missing_task_trials",
                }
            )
            continue

        # Aggregate overall per task AND separately per distinct condition (e.g., gap vs overlap, congruent vs incongruent)
        groups: list[tuple[str, pd.DataFrame]] = [("all", tdf)]
        distinct_conds = sorted([str(c) for c in tdf["condition"].dropna().unique() if str(c).strip()])
        if len(distinct_conds) > 1:
            for cond in distinct_conds:
                groups.append((cond, tdf[tdf["condition"].astype(str) == cond]))

        for cond_label, gdf in groups:
            rec: dict[str, Any] = {
                "participant_id": participant_id,
                "session_id": session_id,
                "task_id": task_id,
                "condition_group": cond_label,
                "primary_source_paper": TASK_FEATURE_MAP[task_id]["primary_paper"],
                "detectors_used": ",".join(TASK_FEATURE_MAP[task_id]["detectors"]),
                "n_trials_total": int(len(gdf)),
                "n_trials_valid_gaze": int((gdf["n_gaze_valid_frames"] > 0).sum()) if "n_gaze_valid_frames" in gdf.columns else 0,
                "n_trials_valid_face": int((gdf["n_face_valid_frames"] > 0).sum()) if "n_face_valid_frames" in gdf.columns else 0,
                "calibration_valid": bool(calibration_info.get("is_valid", False)),
                "openface_available": bool(model_status.get("openface_available", False)),
                "emonet_available": bool(model_status.get("emonet_available", False)),
                "mediapipe_available": bool(model_status.get("mediapipe_available", False)),
            }

            any_numeric_valid = False
            for col in gdf.columns:
                if col in _NON_FEATURE_COLS:
                    continue
                vals = pd.to_numeric(gdf[col], errors="coerce").dropna()
                if len(vals) == 0:
                    rec[f"{col}__mean"] = np.nan
                    rec[f"{col}__sd"] = np.nan
                    rec[f"{col}__n_valid"] = 0
                else:
                    any_numeric_valid = True
                    rec[f"{col}__mean"] = round(float(vals.mean()), 5)
                    rec[f"{col}__sd"] = round(float(vals.std(ddof=1)), 5) if len(vals) >= 2 else np.nan
                    rec[f"{col}__n_valid"] = int(len(vals))

            rec["missing_data_indicator"] = not (rec["n_trials_valid_gaze"] > 0 or rec["n_trials_valid_face"] > 0)
            rec["feature_provenance"] = (
                f"source={TASK_FEATURE_MAP[task_id]['primary_paper']};"
                f"detectors={'+'.join(TASK_FEATURE_MAP[task_id]['detectors'])};"
                f"gaze_proxy=OpenFace_calibrated_webcam;"
                f"emotion_model=EmoNet_8_substitution"
            )
            rows.append(rec)

    return pd.DataFrame(rows)


def build_feature_extraction_report(cfg: Phase2Config) -> pd.DataFrame:
    """Build Section 9.F `feature_extraction_report.csv` documenting every feature's provenance."""
    records: list[dict[str, Any]] = [
        # --- Yoo et al. (2024) ---
        {
            "feature_name": "yoo_fixation_count / total / mean / max",
            "mathematical_formula": "N; sum(d_i); sum(d_i)/N; max(d_i) where d_i = end_i - start_i > 70 ms",
            "source_paper": "Yoo et al. (2024)",
            "detector_used": "yoo_spatial_clustering_inspired",
            "input_model": "OpenFace calibrated 2D gaze (webcam proxy)",
            "task": "prosaccade, antisaccade, memory_guided_saccade, change_detection, stroop",
            "evidence_status": "PAPER-DEFINED (omitted spatial threshold)",
            "missing_parameters": f"Spatial distance threshold not disclosed by Yoo et al. (set to {cfg.yoo_spatial_threshold_px} px)",
            "exact_replication_possible": False,
            "implementation_deviations": "Labelled Yoo-inspired; webcam OpenFace proxy replaces SeeSo SDK tablet eye tracker.",
        },
        {
            "feature_name": "yoo_saccade_count / total / mean / max",
            "mathematical_formula": "N; sum(d_i); sum(d_i)/N; max(d_i) over intervening saccades between consecutive fixations",
            "source_paper": "Yoo et al. (2024)",
            "detector_used": "yoo_interfixation_saccade_inspired",
            "input_model": "OpenFace calibrated 2D gaze (webcam proxy)",
            "task": "prosaccade, antisaccade, memory_guided_saccade, change_detection, stroop",
            "evidence_status": "PAPER-DEFINED (omitted saccade onset/offset detector)",
            "missing_parameters": "Complete saccade onset/offset velocity detector not disclosed by Yoo et al.",
            "exact_replication_possible": False,
            "implementation_deviations": "Candidate saccades defined as valid inter-fixation movements >=15 ms.",
        },
        {
            "feature_name": "yoo_saccade_degree_mean / sd / total",
            "mathematical_formula": "theta_i = arccos(u_start . u_end) * 180 / pi; mean, SD(ddof=1), sum",
            "source_paper": "Yoo et al. (2024)",
            "detector_used": "yoo_interfixation_saccade_inspired",
            "input_model": "OpenFace 3D unit gaze direction vectors (or visual-angle fallback)",
            "task": "prosaccade, antisaccade, memory_guided_saccade, change_detection, stroop",
            "evidence_status": "STANDARD/REPORTED-METRIC",
            "missing_parameters": "Paper reports degree metrics without publishing angular conversion formula",
            "exact_replication_possible": False,
            "implementation_deviations": "Uses standard 3D unit-vector dot-product angle documented in Research Brief Section 9.1.",
        },
        {
            "feature_name": "yoo_mean_gaze_x_px / yoo_mean_gaze_y_px",
            "mathematical_formula": "mean(cal_gaze_x_px), mean(cal_gaze_y_px) over valid calibrated frames",
            "source_paper": "Yoo et al. (2024)",
            "detector_used": "calibrated_gaze_stream",
            "input_model": "OpenFace calibrated 2D gaze (webcam proxy)",
            "task": "prosaccade, antisaccade, memory_guided_saccade, change_detection, stroop",
            "evidence_status": "PAPER-DEFINED (coordinate normalization unspecified)",
            "missing_parameters": "Coordinate normalization convention not specified",
            "exact_replication_possible": False,
            "implementation_deviations": "Reported in calibrated screen pixels.",
        },
        {
            "feature_name": "yoo_screen_valid_duration_ms / yoo_hit_count / yoo_elapsed_time_ms",
            "mathematical_formula": "sum(contiguous valid dt); count(is_correct==true); trial_offset_ms - trial_onset_ms",
            "source_paper": "Yoo et al. (2024)",
            "detector_used": "task_logger + gaze_validity_stream",
            "input_model": "Phase 1 task logs + OpenFace validity",
            "task": "prosaccade, antisaccade, memory_guided_saccade, change_detection, stroop",
            "evidence_status": "STANDARD/REPORTED-METRIC",
            "missing_parameters": "Exact screen-duration segmentation and hit-count rules not specified",
            "exact_replication_possible": False,
            "implementation_deviations": "Operationalized using contiguous valid gaze intervals <=120 ms and Phase 1 response_events.csv.",
        },
        # --- Wiebe et al. (2024) ---
        {
            "feature_name": "wiebe_mean_saccade_duration_ndp_ms / fixation_duration_cv_ndp_dp / saccade_peak_velocity_cv_ndp",
            "mathematical_formula": "sum(d_i)/N; SD(d_i)/mean(d_i); SD(peak_vel_i)/mean(peak_vel_i) via NH2010 adaptive median detector",
            "source_paper": "Wiebe et al. (2024) + Wiebe et al. (2023) [8] + Nyström & Holmqvist (2010)",
            "detector_used": "wiebe_nystrom_holmqvist",
            "input_model": "Requires high-rate (>=60 Hz) binocular infrared eye tracker + VR NDP/DP blocks",
            "task": "NDP / DP VR paradigm (unavailable in Phase 1 webcam tasks)",
            "evidence_status": "PAPER-DEFINED (UNAVAILABLE ON ORDINARY WEBCAM)",
            "missing_parameters": "Exact [8] gap limit & Savitzky-Golay window code; high-rate binocular infrared hardware & VR NDP/DP blocks",
            "exact_replication_possible": False,
            "implementation_deviations": "Authentic NH2010 preprocessing + median detector implemented and unit-tested, but marked UNAVAILABLE (NaN) on Phase 1 30fps webcam recordings per Section 9.2/14.",
        },
        # --- Azevedo et al. (2026) Gaze ---
        {
            "feature_name": "azevedo_ivt_fixation_count / mean_duration_ms / duration_cv",
            "mathematical_formula": "N; sum(d_i)/N; SD(d_i)/mean(d_i) over I-VT fixations >= 100 ms",
            "source_paper": "Azevedo et al. (2026)",
            "detector_used": "azevedo_ivt",
            "input_model": "OpenFace calibrated 2D gaze (webcam proxy for Tobii 4C 90 Hz)",
            "task": "rapid_naming, emotion_naming",
            "evidence_status": "PAPER-PARAMETER (velocity threshold omitted)",
            "missing_parameters": f"Numeric I-VT velocity threshold not disclosed by Azevedo et al. (set to {cfg.azevedo_ivt_velocity_threshold_deg_s} deg/s)",
            "exact_replication_possible": False,
            "implementation_deviations": "Webcam proxy (<=30 fps) replaces Tobii Eye Tracker 4C (90 Hz).",
        },
        {
            "feature_name": "azevedo_gaze_path_length_px / azevedo_gaze_path_length_deg",
            "mathematical_formula": "sum(distance(gaze_j, gaze_{j-1})) over contiguous valid segments (dt <= 120 ms; gaps not bridged)",
            "source_paper": "Azevedo et al. (2026)",
            "detector_used": "calibrated_gaze_stream",
            "input_model": "OpenFace calibrated 2D gaze",
            "task": "rapid_naming, emotion_naming",
            "evidence_status": "STANDARD/REPORTED-METRIC",
            "missing_parameters": "Coordinate units and gap policy not disclosed in paper",
            "exact_replication_possible": False,
            "implementation_deviations": "Reported explicitly in both pixels and visual-angle degrees; invalid gaps never bridged.",
        },
        {
            "feature_name": "azevedo_interfixation_interval_sd_ms",
            "mathematical_formula": "SD(start_{i+1} - end_i, ddof=1) over consecutive I-VT fixations",
            "source_paper": "Azevedo et al. (2026)",
            "detector_used": "azevedo_ivt",
            "input_model": "OpenFace calibrated 2D gaze",
            "task": "rapid_naming, emotion_naming",
            "evidence_status": "STANDARD/REPORTED-METRIC",
            "missing_parameters": "Exact variability estimator (sample vs population SD) not disclosed",
            "exact_replication_possible": False,
            "implementation_deviations": "Uses unbiased sample SD (ddof=1).",
        },
        {
            "feature_name": "aoi_fixation_count_face_<emotion> / aoi_gaze_proportion_face_<emotion>",
            "mathematical_formula": "count(fix in face AOI_e); count(fix in face AOI_e) / eligible_face_fixations",
            "source_paper": "Azevedo et al. (2026)",
            "detector_used": "azevedo_ivt + Phase 1 AOI rectangles",
            "input_model": "OpenFace calibrated 2D gaze + Phase 1 stimulus_events.csv",
            "task": "emotion_naming",
            "evidence_status": "PAPER-DEFINED / STANDARD",
            "missing_parameters": f"AOI margin tolerance not specified (set to {cfg.aoi_margin_px} px); zero denominator yields NaN",
            "exact_replication_possible": False,
            "implementation_deviations": "Stimulus emotion strictly separated from participant facial expression; unshown 5th emotion on 4-face trials logged as NaN.",
        },
        {
            "feature_name": "negative_to_positive_fixation_ratio",
            "mathematical_formula": "fixations({sadness, anger, fear}) / fixations({happiness}); NaN if denominator == 0",
            "source_paper": "Azevedo et al. (2026)",
            "detector_used": "azevedo_ivt + Phase 1 AOI rectangles",
            "input_model": "OpenFace calibrated 2D gaze + Phase 1 stimulus_events.csv",
            "task": "emotion_naming",
            "evidence_status": "STANDARD/REPORTED-METRIC",
            "missing_parameters": "Exact negative/positive grouping and zero-denominator handling not specified by paper",
            "exact_replication_possible": False,
            "implementation_deviations": "Explicit grouping: negative={sadness,anger,fear}, positive={happiness}, surprise excluded as valence-ambiguous; zero denominator -> NaN + QC flag.",
        },
        # --- Azevedo et al. (2026) / EmoNet Facial Expressions ---
        {
            "feature_name": f"emonet_duration_ms_<emotion> / emonet_fraction_<emotion> ({', '.join(AZEVEDO_TARGET_EMOTIONS)} + neutral/disgust/contempt)",
            "mathematical_formula": "T_e = sum(delta_t over valid frames labelled e); fraction = T_e / total_valid_observation_time",
            "source_paper": "Azevedo et al. (2026)",
            "detector_used": "Toisoul_et_al_2021_EmoNet_8 (softmax over raw logits)",
            "input_model": "EmoNet emonet_8.pth on MediaPipe face crops",
            "task": "rapid_naming, emotion_naming",
            "evidence_status": "STANDARD/REPORTED-METRIC (MODEL SUBSTITUTION)",
            "missing_parameters": "Episode segmentation and exact HSE-AffectNet checkpoint not disclosed by Azevedo et al.",
            "exact_replication_possible": False,
            "implementation_deviations": "EmoNet (8-class) substitutes for HSE-AffectNet; missing faces never treated as neutral; neutral/disgust/contempt preserved separately; outputs reflect visible expression, not internal emotion.",
        },
        # --- Supporting Geometry (MediaPipe) ---
        {
            "feature_name": "mp_face_valid / mp_mean_ear / mp_blink_likely / mp_head_pitch_yaw_roll / mp_iris_norm_xy",
            "mathematical_formula": "MediaPipe Tasks FaceLandmarker 478-point geometry & transformation matrix",
            "source_paper": "Supporting reference [6] MediaPipe Face Landmarker",
            "detector_used": "MediaPipe Tasks FaceLandmarker (float16)",
            "input_model": "MediaPipe FaceLandmarker",
            "task": "all 7 tasks + calibration (supporting quality/geometry only)",
            "evidence_status": "SUPPORTING_GEOMETRY_ONLY",
            "missing_parameters": "None",
            "exact_replication_possible": True,
            "implementation_deviations": "Used strictly for face cropping, blink/tracking QC, and head geometry — NEVER treated as calibrated screen gaze.",
        },
    ]

    # Append explicitly excluded under-specified metrics for complete auditability
    for excl in EXCLUDED_UNDERSPECIFIED_METRICS:
        records.append(
            {
                "feature_name": excl["feature_name"],
                "mathematical_formula": "EXCLUDED — NOT INVENTED",
                "source_paper": excl["source_paper"],
                "detector_used": "EXCLUDED",
                "input_model": "N/A",
                "task": "excluded",
                "evidence_status": "NOT REPRODUCIBLE FROM PAPER (EXCLUDED)",
                "missing_parameters": excl["reason"],
                "exact_replication_possible": False,
                "implementation_deviations": "Intentionally excluded per Research Brief Section 11.3 / Phase 2 Section 6.C.",
            }
        )

    return pd.DataFrame(records)
