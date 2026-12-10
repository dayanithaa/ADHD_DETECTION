"""Trial-level feature computation enforcing the strict Section 7 task-to-feature mapping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phase2.aoi_analysis import assign_fixations_to_aois, compute_aoi_fixation_metrics, extract_trial_aois
from phase2.config import Phase2Config, TASK_FEATURE_MAP
from phase2.emotion_features import compute_emotion_duration_features
from phase2.eye_tracking_features import (
    compute_azevedo_gaze_features,
    compute_wiebe_features,
    compute_yoo_features,
)
from phase2.fixation_detection import detect_azevedo_ivt_events, detect_yoo_spatial_fixations
from phase2.saccade_detection import extract_yoo_saccades


def extract_task_trial_features(
    participant_id: str,
    session_id: str,
    task_id: str,
    task_frames_df: pd.DataFrame,
    stimulus_events_df: pd.DataFrame,
    response_events_df: pd.DataFrame,
    trial_metadata_df: pd.DataFrame,
    cfg: Phase2Config,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute trial-level features and event tables for one task, respecting TASK_FEATURE_MAP.

    Returns:
      (trial_feature_rows, fixation_event_rows, saccade_event_rows)
    """
    mapping = TASK_FEATURE_MAP.get(task_id, {})
    all_fixations: list[dict[str, Any]] = []
    all_saccades: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    if trial_metadata_df.empty or "task_id" not in trial_metadata_df.columns:
        return trial_rows, all_fixations, all_saccades

    tdf = trial_metadata_df[trial_metadata_df["task_id"] == task_id].copy()
    if tdf.empty:
        return trial_rows, all_fixations, all_saccades

    # Exclude practice trials from experimental aggregation while preserving order
    if "is_practice" in tdf.columns:
        tdf = tdf[tdf["is_practice"].astype(str).str.lower() != "true"].copy()

    for _, trow in tdf.iterrows():
        trial_id = str(trow.get("trial_id", ""))
        trial_index = int(trow["trial_index"]) if pd.notna(trow.get("trial_index")) else 0
        condition = str(trow.get("condition", "")) if pd.notna(trow.get("condition")) else ""
        target_location = str(trow.get("target_location", "")) if pd.notna(trow.get("target_location")) else ""
        completion_status = str(trow.get("trial_completion_status", "")) if pd.notna(trow.get("trial_completion_status")) else ""

        # Slice frames belonging strictly to this trial
        if not task_frames_df.empty and "trial_id" in task_frames_df.columns:
            tr_frames = task_frames_df[task_frames_df["trial_id"] == trial_id].copy()
        else:
            tr_frames = pd.DataFrame()

        # Slice response events for this trial
        tr_resp = pd.DataFrame()
        if not response_events_df.empty and {"task_id", "trial_id"}.issubset(response_events_df.columns):
            tr_resp = response_events_df[
                (response_events_df["task_id"] == task_id) & (response_events_df["trial_id"] == trial_id)
            ]

        n_frames = len(tr_frames)
        n_face_valid = int(tr_frames["mp_face_valid"].astype(bool).sum()) if ("mp_face_valid" in tr_frames.columns and n_frames > 0) else 0
        n_gaze_valid = int(tr_frames["cal_gaze_valid"].astype(bool).sum()) if ("cal_gaze_valid" in tr_frames.columns and n_frames > 0) else 0

        aois = extract_trial_aois(stimulus_events_df, task_id, trial_id)

        row_out: dict[str, Any] = {
            "participant_id": participant_id,
            "session_id": session_id,
            "task_id": task_id,
            "trial_id": trial_id,
            "trial_index": trial_index,
            "condition": condition,
            "target_location": target_location,
            "trial_completion_status": completion_status,
            "primary_source_paper": mapping.get("primary_paper", ""),
            "n_frames": n_frames,
            "n_face_valid_frames": n_face_valid,
            "n_gaze_valid_frames": n_gaze_valid,
            "valid_gaze_ratio": round(n_gaze_valid / n_frames, 5) if n_frames > 0 else np.nan,
            "valid_face_ratio": round(n_face_valid / n_frames, 5) if n_frames > 0 else np.nan,
        }

        # Task response latency from Phase 1 trial_metadata (where applicable, e.g., Stroop / Change Detection / Emotion Naming)
        if pd.notna(trow.get("response_latency_ms")):
            row_out["task_response_latency_ms"] = round(float(trow["response_latency_ms"]), 3)
        else:
            row_out["task_response_latency_ms"] = np.nan

        # --- Yoo et al. (2024) Spatial Clustering (Tasks 1–5) ---
        if mapping.get("extract_yoo"):
            yoo_fix = detect_yoo_spatial_fixations(tr_frames, cfg, participant_id, task_id, trial_id)
            if aois:
                yoo_fix = assign_fixations_to_aois(yoo_fix, aois, margin_px=cfg.aoi_margin_px)
            yoo_sac = extract_yoo_saccades(yoo_fix, cfg)
            all_fixations.extend(yoo_fix)
            all_saccades.extend(yoo_sac)

            yoo_feats = compute_yoo_features(
                trial_frames_df=tr_frames,
                yoo_fixations=yoo_fix,
                yoo_saccades=yoo_sac,
                trial_meta_row=trow.to_dict(),
                trial_responses_df=tr_resp,
                cfg=cfg,
            )
            row_out.update(yoo_feats)

        # --- Azevedo et al. (2026) I-VT Gaze & AOI Features (Tasks 6–7) ---
        if mapping.get("extract_azevedo_gaze"):
            ivt_fix, ivt_sac = detect_azevedo_ivt_events(tr_frames, cfg, participant_id, task_id, trial_id)
            if aois:
                ivt_fix = assign_fixations_to_aois(ivt_fix, aois, margin_px=cfg.aoi_margin_px)
            all_fixations.extend(ivt_fix)
            all_saccades.extend(ivt_sac)

            az_gaze = compute_azevedo_gaze_features(tr_frames, ivt_fix, cfg)
            row_out.update(az_gaze)

            if aois:
                aoi_metrics = compute_aoi_fixation_metrics(ivt_fix, aois)
                row_out.update(aoi_metrics)

        # --- Azevedo et al. (2026) / EmoNet Participant Facial Expression Duration (Tasks 6–7) ---
        if mapping.get("extract_emotion_duration"):
            em_feats = compute_emotion_duration_features(tr_frames, cfg)
            row_out.update(em_feats)

        # --- Wiebe et al. (2024) Strict Replication Status ---
        # Phase 1 webcam tasks do not contain VR NDP/DP blocks or >=60 Hz infrared binocular tracking.
        # Record explicitly as unavailable rather than fabricating proxy numbers.
        wiebe_unavailable = compute_wiebe_features(
            nh_fixations_ndp=[],
            nh_saccades_ndp=[],
            nh_fixations_dp=[],
            strict_replication_eligible=False,
            ineligible_reason="Phase 1 30fps webcam tasks lack VR NDP/DP blocks and high-rate binocular infrared tracking.",
        )
        row_out["wiebe_strict_replication_available"] = wiebe_unavailable["wiebe_strict_replication_available"]

        trial_rows.append(row_out)

    return trial_rows, all_fixations, all_saccades
