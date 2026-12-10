"""Facial emotion duration features (Section 11 of Research Brief — Azevedo et al. 2026 / EmoNet).

Calculates:
  T_e = Σ Δt over valid participant-face frames labelled emotion e
  Fraction_e = T_e / Total valid observation time

Strict constraints enforced:
- Uses actual frame timestamp intervals Δt (never assumes uniform frame duration).
- Does NOT bridge invalid/missing-face gaps > max_frame_gap_ms.
- Does NOT treat missing-face frames as neutral.
- Retains `neutral`, `disgust`, and `contempt` separately from the 5 Azevedo target emotions.
- Explicitly excludes under-specified metrics (emotion intensity, transition rate,
  valence balance, composite indices AII/OCI/ERI/VEI/SEI, gaze-emotion congruence).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phase2.config import AZEVEDO_TARGET_EMOTIONS, EMONET_8_CLASSES, Phase2Config


def compute_emotion_duration_features(
    trial_frames_df: pd.DataFrame,
    cfg: Phase2Config,
) -> dict[str, Any]:
    """Compute per-class expression duration (ms) and duration fraction for a single trial."""
    feats: dict[str, Any] = {
        "emotion_total_frames": int(len(trial_frames_df)),
        "emotion_valid_face_frames": 0,
        "emotion_valid_observation_time_ms": 0.0,
        "emotion_valid_frame_coverage": np.nan,
    }

    all_classes = list(EMONET_8_CLASSES.values())
    for cls_name in all_classes:
        feats[f"emonet_duration_ms_{cls_name}"] = np.nan
        feats[f"emonet_fraction_{cls_name}"] = np.nan

    # Exploratory continuous valence/arousal summaries (retained separately, never mapped from labels)
    feats["emonet_valence_mean_exploratory"] = np.nan
    feats["emonet_arousal_mean_exploratory"] = np.nan

    if trial_frames_df.empty or "emonet_valid" not in trial_frames_df.columns:
        return feats

    sub = trial_frames_df.sort_values("frame_timestamp_ms").reset_index(drop=True)
    n = len(sub)
    valid_mask = sub["emonet_valid"].astype(bool).to_numpy()
    n_valid = int(valid_mask.sum())
    feats["emotion_valid_face_frames"] = n_valid
    feats["emotion_valid_frame_coverage"] = round(n_valid / n, 5) if n > 0 else np.nan

    if n_valid == 0:
        return feats

    ts = sub["frame_timestamp_ms"].to_numpy(dtype=float)
    labels = sub["emonet_predicted_emotion"].fillna("").astype(str).to_numpy()

    # Estimate median frame interval strictly for single trailing valid frames
    pos_dts = np.diff(ts)
    pos_dts = pos_dts[(pos_dts > 0) & (pos_dts <= cfg.max_frame_gap_ms)]
    fallback_dt = float(np.median(pos_dts)) if len(pos_dts) > 0 else (1000.0 / 30.0)

    durations_ms: dict[str, float] = {cls_name: 0.0 for cls_name in all_classes}
    total_valid_ms = 0.0

    for i in range(n):
        if not valid_mask[i]:
            continue
        lbl = labels[i].strip().lower()
        if lbl not in durations_ms:
            continue

        # Actual timestamp interval Δt to the next frame if contiguous & within gap limit
        if i + 1 < n:
            dt = float(ts[i + 1] - ts[i])
            if 0.0 < dt <= cfg.max_frame_gap_ms:
                frame_dt = dt
            else:
                frame_dt = fallback_dt
        else:
            frame_dt = fallback_dt

        durations_ms[lbl] += frame_dt
        total_valid_ms += frame_dt

    feats["emotion_valid_observation_time_ms"] = round(total_valid_ms, 3)

    if total_valid_ms > 0.0:
        for cls_name in all_classes:
            dur = durations_ms[cls_name]
            feats[f"emonet_duration_ms_{cls_name}"] = round(dur, 3)
            feats[f"emonet_fraction_{cls_name}"] = round(dur / total_valid_ms, 5)

    # Continuous valence & arousal (exploratory only)
    valid_df = sub[valid_mask]
    if "emonet_valence" in valid_df.columns and valid_df["emonet_valence"].notna().any():
        feats["emonet_valence_mean_exploratory"] = round(float(valid_df["emonet_valence"].mean()), 5)
    if "emonet_arousal" in valid_df.columns and valid_df["emonet_arousal"].notna().any():
        feats["emonet_arousal_mean_exploratory"] = round(float(valid_df["emonet_arousal"].mean()), 5)

    return feats
