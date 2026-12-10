"""AOI extraction from Phase 1 stimulus logs, fixation-to-AOI assignment, and
Azevedo et al. (2026) emotion-specific gaze allocation & negative-to-positive ratio.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from phase2.config import (
    AMBIGUOUS_VALENCE_EMOTIONS,
    AZEVEDO_TARGET_EMOTIONS,
    NEGATIVE_EMOTIONS,
    POSITIVE_EMOTIONS,
)


def extract_trial_aois(stimulus_events_df: pd.DataFrame, task_id: str, trial_id: str) -> list[dict[str, Any]]:
    """Build bounding-box AOI definitions for a single trial from Phase 1 stimulus_events.csv."""
    if stimulus_events_df.empty:
        return []
    sub = stimulus_events_df[
        (stimulus_events_df["task_id"] == task_id) & (stimulus_events_df["trial_id"] == trial_id)
    ]
    if sub.empty:
        return []

    aois: list[dict[str, Any]] = []
    for _, row in sub.iterrows():
        ev_type = str(row.get("event_type", ""))
        if ev_type in ("task_start", "task_end", "experimenter_pause", "experimenter_resume"):
            continue
        x = row.get("stimulus_x")
        y = row.get("stimulus_y")
        w = row.get("stimulus_w")
        h = row.get("stimulus_h")
        if any(pd.isna(v) for v in (x, y, w, h)):
            continue
        x_f, y_f, w_f, h_f = float(x), float(y), float(w), float(h)
        if w_f <= 0 or h_f <= 0:
            continue

        meta = {}
        raw_meta = row.get("metadata_json")
        if pd.notna(raw_meta) and str(raw_meta).strip():
            try:
                meta = json.loads(str(raw_meta))
            except Exception:
                meta = {}

        if task_id == "emotion_naming" and ev_type == "emotion_face_stimulus":
            stim_em = str(meta.get("stimulus_emotion", "")).strip().lower()
            aoi_id = f"face_{stim_em}" if stim_em else f"face_{row.get('target_location', '')}"
            aois.append(
                {
                    "aoi_id": aoi_id,
                    "aoi_type": "emotion_face",
                    "stimulus_emotion": stim_em,
                    "quadrant": str(row.get("target_location", "")),
                    "image_id": str(row.get("stimulus_id", "")),
                    "x": x_f,
                    "y": y_f,
                    "w": w_f,
                    "h": h_f,
                }
            )
        elif task_id == "rapid_naming" and ev_type == "grid_shape_item":
            aois.append(
                {
                    "aoi_id": str(row.get("stimulus_id", "")),
                    "aoi_type": "rapid_naming_item",
                    "x": x_f,
                    "y": y_f,
                    "w": w_f,
                    "h": h_f,
                }
            )
        elif ev_type in ("peripheral_target", "peripheral_target_flash", "stroop_stimulus", "image_1_presentation", "fixation_point"):
            aois.append(
                {
                    "aoi_id": f"{ev_type}_{row.get('target_location', '')}",
                    "aoi_type": ev_type,
                    "x": x_f,
                    "y": y_f,
                    "w": w_f,
                    "h": h_f,
                }
            )
    return aois


def assign_fixations_to_aois(
    fixations: list[dict[str, Any]],
    aois: list[dict[str, Any]],
    margin_px: float = 10.0,
) -> list[dict[str, Any]]:
    """Assign each fixation event to the matching AOI based on its mean screen gaze position."""
    for fix in fixations:
        gx = fix.get("mean_x_px")
        gy = fix.get("mean_y_px")
        if gx is None or gy is None or not (np.isfinite(gx) and np.isfinite(gy)):
            fix["aoi"] = "invalid_gaze"
            continue
        matched = "outside_aoi"
        for aoi in aois:
            if (
                (aoi["x"] - margin_px) <= gx <= (aoi["x"] + aoi["w"] + margin_px)
                and (aoi["y"] - margin_px) <= gy <= (aoi["y"] + aoi["h"] + margin_px)
            ):
                matched = aoi["aoi_id"]
                break
        fix["aoi"] = matched
    return fixations


def compute_aoi_fixation_metrics(
    fixations: list[dict[str, Any]],
    aois: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-AOI fixation count, mean duration, and CV, plus Emotion Naming gaze allocation."""
    metrics: dict[str, Any] = {}
    if not aois:
        return metrics

    # Total task-relevant AOI fixations
    aoi_ids = {a["aoi_id"] for a in aois}
    in_aoi_fix = [f for f in fixations if f.get("aoi") in aoi_ids]
    metrics["aoi_total_fixation_count"] = len(in_aoi_fix)
    if in_aoi_fix:
        durs = np.array([float(f["duration_ms"]) for f in in_aoi_fix], dtype=float)
        mean_d = float(np.mean(durs))
        metrics["aoi_mean_fixation_duration_ms"] = round(mean_d, 3)
        if len(durs) >= 2 and mean_d > 0:
            metrics["aoi_fixation_duration_cv"] = round(float(np.std(durs, ddof=1) / mean_d), 5)
        else:
            metrics["aoi_fixation_duration_cv"] = np.nan
    else:
        metrics["aoi_mean_fixation_duration_ms"] = np.nan
        metrics["aoi_fixation_duration_cv"] = np.nan

    # Emotion Naming specific AOIs (4 simultaneous faces drawn from 5 Ekman categories)
    face_aois = [a for a in aois if a.get("aoi_type") == "emotion_face"]
    if face_aois:
        shown_emotions = {a["stimulus_emotion"] for a in face_aois if a.get("stimulus_emotion")}
        face_aoi_ids = {a["aoi_id"] for a in face_aois}
        eligible_face_fix = [f for f in fixations if f.get("aoi") in face_aoi_ids]
        eligible_total = len(eligible_face_fix)
        metrics["emotion_aoi_eligible_face_fixations"] = eligible_total

        counts_by_emotion: dict[str, int] = {}
        for em in AZEVEDO_TARGET_EMOTIONS:
            if em not in shown_emotions:
                # Emotion face was NOT displayed on this trial (4 of 5 shown per trial) -> NaN, not 0
                metrics[f"aoi_fixation_count_face_{em}"] = np.nan
                metrics[f"aoi_mean_duration_ms_face_{em}"] = np.nan
                metrics[f"aoi_gaze_proportion_face_{em}"] = np.nan
                continue

            em_fix = [f for f in eligible_face_fix if f.get("aoi") == f"face_{em}"]
            cnt = len(em_fix)
            counts_by_emotion[em] = cnt
            metrics[f"aoi_fixation_count_face_{em}"] = cnt
            metrics[f"aoi_mean_duration_ms_face_{em}"] = (
                round(float(np.mean([float(f["duration_ms"]) for f in em_fix])), 3) if cnt > 0 else np.nan
            )
            # Explicit zero-denominator handling
            metrics[f"aoi_gaze_proportion_face_{em}"] = (
                round(cnt / eligible_total, 5) if eligible_total > 0 else np.nan
            )

        # Negative-to-positive fixation ratio (explicit grouping & zero-denominator handling)
        # Negative = {sadness, anger, fear}; Positive = {happiness}; Ambiguous excluded = {surprise}
        neg_fix = sum(counts_by_emotion.get(e, 0) for e in NEGATIVE_EMOTIONS if e in shown_emotions)
        pos_fix = sum(counts_by_emotion.get(e, 0) for e in POSITIVE_EMOTIONS if e in shown_emotions)
        metrics["negative_face_fixation_count"] = neg_fix
        metrics["positive_face_fixation_count"] = pos_fix if any(e in shown_emotions for e in POSITIVE_EMOTIONS) else np.nan

        if any(e in shown_emotions for e in POSITIVE_EMOTIONS) and pos_fix > 0:
            metrics["negative_to_positive_fixation_ratio"] = round(neg_fix / pos_fix, 5)
            metrics["negative_to_positive_zero_denominator"] = False
        else:
            # Never silently divide by zero or assign an arbitrary number
            metrics["negative_to_positive_fixation_ratio"] = np.nan
            metrics["negative_to_positive_zero_denominator"] = True

    return metrics
