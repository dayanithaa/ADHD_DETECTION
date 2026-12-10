"""End-to-end Phase 2 Feature Extraction Pipeline orchestrator.

Processes one Phase 1 participant session and writes all required outputs into:
  <session_dir>/phase2_features/
    frame_level_features.csv
    fixation_events.csv
    saccade_events.csv
    trial_level_features.csv
    participant_level_features.csv
    feature_extraction_report.csv
    quality_control_report.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phase2.config import PHASE1_TASKS, Phase2Config, TASK_FEATURE_MAP
from phase2.emotion_inference import EmoNetExtractor
from phase2.gaze_preprocessing import apply_calibration_to_frames, fit_openface_calibration
from phase2.mediapipe_extractor import MediaPipeFaceExtractor
from phase2.openface_extractor import OpenFaceExtractor
from phase2.participant_aggregation import aggregate_participant_features, build_feature_extraction_report
from phase2.quality_control import run_quality_control
from phase2.session_loader import (
    LoadedSession,
    assign_trials_to_timestamps,
    get_video_frame_timeline,
    load_phase1_session,
)
from phase2.trial_aggregation import extract_task_trial_features


def decode_video_rgb_frames(video_path: Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Decode all RGB frames from an MP4 video via OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()
    return frames, fps


def _extract_single_video_frame_table(
    session: LoadedSession,
    task_id: str,
    mp_extractor: MediaPipeFaceExtractor,
    of_extractor: OpenFaceExtractor,
    emonet_extractor: EmoNetExtractor,
    openface_work_dir: Path,
    run_emonet: bool,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run MediaPipe, OpenFace, and (when applicable) EmoNet on one task/calibration video."""
    vpath = session.video_paths.get(task_id)
    existing_of_csv = session.openface_csv_paths.get(task_id)

    if vpath is None or not vpath.exists():
        return (
            pd.DataFrame(),
            {"task_id": task_id, "decoded_video_frames": 0, "timestamp_sync_ok": False, "notes": ["Video missing."]},
            {"openface_available": False, "valid_frames": 0, "total_frames": 0},
        )

    rgb_frames, fps = decode_video_rgb_frames(vpath)
    n_frames = len(rgb_frames)
    ts_ms, sync_info = get_video_frame_timeline(session, task_id, n_frames, fps)
    trial_ids, is_prac_list, conds = assign_trials_to_timestamps(session, task_id, ts_ms)

    mp_rows = mp_extractor.process_video_frames(rgb_frames, ts_ms)
    of_rows, of_meta = of_extractor.extract_for_task(
        video_path=vpath,
        existing_csv_path=existing_of_csv,
        work_out_dir=openface_work_dir / task_id,
        expected_n_frames=n_frames,
    )
    if run_emonet:
        em_rows = emonet_extractor.process_video_frames(rgb_frames, mp_rows)
    else:
        em_rows = [emonet_extractor._empty_row() for _ in range(n_frames)]

    merged: list[dict[str, Any]] = []
    for i in range(n_frames):
        row: dict[str, Any] = {
            "participant_id": session.participant_id,
            "session_id": session.session_id,
            "task_id": task_id,
            "trial_id": trial_ids[i],
            "is_practice": is_prac_list[i],
            "condition": conds[i],
            "frame_index": i,
            "frame_timestamp_ms": round(float(ts_ms[i]), 3),
        }
        row.update(mp_rows[i])
        row.update(of_rows[i])
        row.update(em_rows[i])
        merged.append(row)

    return pd.DataFrame(merged), sync_info, of_meta


def run_phase2_pipeline(
    session_dir: Path,
    cfg: Phase2Config | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 2 feature extraction pipeline on a Phase 1 session directory."""
    cfg = cfg or Phase2Config()
    session = load_phase1_session(session_dir)
    out_dir = Path(output_dir) if output_dir is not None else (session.session_dir / "phase2_features")
    out_dir.mkdir(parents=True, exist_ok=True)
    openface_work_dir = out_dir / "_openface_cli_out"

    # Initialize models (inspecting actual availability & checkpoint schemas)
    mp_extractor = MediaPipeFaceExtractor(cfg.mediapipe_model_path)
    of_extractor = OpenFaceExtractor(openface_bin=cfg.openface_bin, min_confidence=cfg.openface_min_confidence)
    emonet_extractor = EmoNetExtractor(
        checkpoint_path=cfg.emonet_checkpoint_path,
        device=cfg.emonet_device,
        batch_size=cfg.emonet_batch_size,
        pad_ratio=cfg.emonet_face_pad_ratio,
    )

    sync_reports: dict[str, dict[str, Any]] = {}
    openface_any_available = False
    openface_reasons: list[str] = []

    # --- STEP 1: Process Calibration Video & Fit OpenFace Gaze Calibration ---
    cal_df, cal_sync, cal_of_meta = _extract_single_video_frame_table(
        session=session,
        task_id="calibration",
        mp_extractor=mp_extractor,
        of_extractor=of_extractor,
        emonet_extractor=emonet_extractor,
        openface_work_dir=openface_work_dir,
        run_emonet=False,
    )
    sync_reports["calibration"] = cal_sync
    if cal_of_meta.get("openface_available"):
        openface_any_available = True
    elif cal_of_meta.get("unavailable_reason"):
        openface_reasons.append(cal_of_meta["unavailable_reason"])

    cal_model = fit_openface_calibration(cal_df, session.calibration_metadata, cfg)
    cal_df = apply_calibration_to_frames(cal_df, cal_model, cfg)

    all_frame_dfs: list[pd.DataFrame] = []
    if not cal_df.empty:
        all_frame_dfs.append(cal_df)

    all_trial_rows: list[dict[str, Any]] = []
    all_fixation_rows: list[dict[str, Any]] = []
    all_saccade_rows: list[dict[str, Any]] = []

    # --- STEP 2: Process All Seven Cognitive/Visual Tasks ---
    for task_id in PHASE1_TASKS:
        should_run_emonet = bool(
            cfg.run_emonet_all_tasks or TASK_FEATURE_MAP.get(task_id, {}).get("extract_emotion_duration", False)
        )
        t_df, t_sync, t_of_meta = _extract_single_video_frame_table(
            session=session,
            task_id=task_id,
            mp_extractor=mp_extractor,
            of_extractor=of_extractor,
            emonet_extractor=emonet_extractor,
            openface_work_dir=openface_work_dir,
            run_emonet=should_run_emonet,
        )
        sync_reports[task_id] = t_sync
        if t_of_meta.get("openface_available"):
            openface_any_available = True

        t_df = apply_calibration_to_frames(t_df, cal_model, cfg)
        if not t_df.empty:
            all_frame_dfs.append(t_df)

        # Task-specific event detection & trial-level features
        tr_rows, fix_rows, sac_rows = extract_task_trial_features(
            participant_id=session.participant_id,
            session_id=session.session_id,
            task_id=task_id,
            task_frames_df=t_df,
            stimulus_events_df=session.stimulus_events,
            response_events_df=session.response_events,
            trial_metadata_df=session.trial_metadata,
            cfg=cfg,
        )
        all_trial_rows.extend(tr_rows)
        all_fixation_rows.extend(fix_rows)
        all_saccade_rows.extend(sac_rows)

    # Assemble canonical DataFrames (ensuring explicit schemas even when empty)
    frame_df = pd.concat(all_frame_dfs, ignore_index=True) if all_frame_dfs else pd.DataFrame(
        columns=["participant_id", "session_id", "task_id", "trial_id", "frame_timestamp_ms", "mp_face_valid", "cal_gaze_valid"]
    )
    fixation_df = pd.DataFrame(
        all_fixation_rows,
        columns=[
            "participant_id", "task_id", "trial_id", "detector_name",
            "start_timestamp_ms", "end_timestamp_ms", "duration_ms",
            "mean_x_px", "mean_y_px", "mean_x_deg", "mean_y_deg",
            "n_samples", "aoi", "validity_status", "implementation_params",
        ],
    ) if all_fixation_rows else pd.DataFrame(
        columns=[
            "participant_id", "task_id", "trial_id", "detector_name",
            "start_timestamp_ms", "end_timestamp_ms", "duration_ms",
            "mean_x_px", "mean_y_px", "mean_x_deg", "mean_y_deg",
            "n_samples", "aoi", "validity_status", "implementation_params",
        ]
    )
    saccade_df = pd.DataFrame(
        all_saccade_rows,
        columns=[
            "participant_id", "task_id", "trial_id", "detector_name",
            "start_timestamp_ms", "end_timestamp_ms", "duration_ms",
            "angular_displacement_deg", "peak_angular_velocity_deg_s", "validity_status",
        ],
    ) if all_saccade_rows else pd.DataFrame(
        columns=[
            "participant_id", "task_id", "trial_id", "detector_name",
            "start_timestamp_ms", "end_timestamp_ms", "duration_ms",
            "angular_displacement_deg", "peak_angular_velocity_deg_s", "validity_status",
        ]
    )
    trial_df = pd.DataFrame(all_trial_rows)

    model_status = {
        "mediapipe_available": mp_extractor.available,
        "mediapipe_reason": mp_extractor.unavailable_reason,
        "openface_available": openface_any_available,
        "openface_binary": str(of_extractor.binary_path) if of_extractor.binary_path else None,
        "openface_reason": openface_reasons[0] if (not openface_any_available and openface_reasons) else "",
        "emonet_available": emonet_extractor.available,
        "emonet_schema": emonet_extractor.schema_info,
        "emonet_reason": emonet_extractor.unavailable_reason,
    }

    participant_df = aggregate_participant_features(
        participant_id=session.participant_id,
        session_id=session.session_id,
        trial_df=trial_df,
        calibration_info=cal_model.to_dict(),
        model_status=model_status,
    )
    feature_report_df = build_feature_extraction_report(cfg)

    qc_report = run_quality_control(
        participant_id=session.participant_id,
        session_id=session.session_id,
        missing_inputs=session.missing_inputs,
        sync_reports=sync_reports,
        calibration_info=cal_model.to_dict(),
        model_status=model_status,
        frame_df=frame_df,
        fixation_df=fixation_df,
        saccade_df=saccade_df,
        trial_df=trial_df,
        cfg=cfg,
    )

    # Write all required outputs
    frame_df.to_csv(out_dir / "frame_level_features.csv", index=False)
    fixation_df.to_csv(out_dir / "fixation_events.csv", index=False)
    saccade_df.to_csv(out_dir / "saccade_events.csv", index=False)
    trial_df.to_csv(out_dir / "trial_level_features.csv", index=False)
    participant_df.to_csv(out_dir / "participant_level_features.csv", index=False)
    feature_report_df.to_csv(out_dir / "feature_extraction_report.csv", index=False)

    with (out_dir / "quality_control_report.json").open("w", encoding="utf-8") as fh:
        json.dump(qc_report, fh, indent=2)
    with (out_dir / "phase2_config_used.json").open("w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)

    return {
        "participant_id": session.participant_id,
        "session_id": session.session_id,
        "output_dir": str(out_dir),
        "counts": {
            "frames": int(len(frame_df)),
            "fixation_events": int(len(fixation_df)),
            "saccade_events": int(len(saccade_df)),
            "trial_rows": int(len(trial_df)),
            "participant_rows": int(len(participant_df)),
            "feature_report_rows": int(len(feature_report_df)),
        },
        "calibration": cal_model.to_dict(),
        "model_status": model_status,
        "quality_control_summary": {
            "passed": qc_report["overall_passed_checks"],
            "total": qc_report["total_checks"],
        },
    }
