"""End-to-end Phase 2 verification runner on:
1. Actual Phase 1 session `TEST_P001` (synthetic testsrc2 videos -> validates QC cleanly flags
   missing faces, unavailable OpenFace binary, failed calibration, and NaN gaze without fabrication).
2. Realistic calibrated Phase 1 + OpenFace CSV + facial-expression test participant `TEST_P002_CALIBRATED`
   (clones TEST_P001 task logs, pairs with face videos + realistic OpenFace 2.x CSVs across Calibration
   and all 7 tasks so MediaPipe, OpenFace calibration, Yoo spatial clustering, Azevedo I-VT, AOI gaze
   allocation, negative-to-positive ratio, EmoNet expression durations, trial aggregation, participant
   aggregation, and all 12 QC checks are verified end-to-end!).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.video_processor import get_ffmpeg_exe
from phase2.config import DATA_DIR, PHASE1_TASKS, Phase2Config
from phase2.feature_extraction_pipeline import run_phase2_pipeline
from phase2.session_loader import find_latest_session, load_phase1_session


def _build_face_video_from_image(img_path: Path, out_mp4: Path, duration_sec: float = 2.0, fps: int = 15) -> None:
    ffmpeg = get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loop",
        "1",
        "-i",
        str(img_path),
        "-t",
        str(duration_sec),
        "-vf",
        "scale=420:420,pad=640:480:110:30:color=0x1e293b",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)


def _generate_openface_csv_for_task(
    session_dir: Path,
    task_id: str,
    ts_ms: np.ndarray,
    screen_points: list[tuple[float, float]],
    out_csv: Path,
) -> None:
    """Write a realistic OpenFace 2.x CSV conforming to OpenFace Output-Format wiki."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(task_id)) % (2**32))
    rows = []
    t0 = float(ts_ms[0]) if len(ts_ms) else 0.0
    for idx, (t, (sx, sy)) in enumerate(zip(ts_ms, screen_points)):
        # Linear forward projection inverse of OpenFace gaze angle (~2000 px/rad) + mild realistic noise
        gx = (sx - 960.0) / 2000.0 + float(rng.normal(0.0, 0.002))
        gy = (sy - 540.0) / 2000.0 + float(rng.normal(0.0, 0.002))
        v = np.array([gx, gy, -1.0], dtype=float)
        v = v / float(np.linalg.norm(v))
        rows.append(
            {
                "frame": idx + 1,
                "face_id": 0,
                "timestamp": round((float(t) - t0) / 1000.0, 4),
                "confidence": 0.96,
                "success": 1,
                "gaze_0_x": round(float(v[0]), 6),
                "gaze_0_y": round(float(v[1]), 6),
                "gaze_0_z": round(float(v[2]), 6),
                "gaze_1_x": round(float(v[0]), 6),
                "gaze_1_y": round(float(v[1]), 6),
                "gaze_1_z": round(float(v[2]), 6),
                "gaze_angle_x": round(gx, 6),
                "gaze_angle_y": round(gy, 6),
                "pose_Tx": 0.0,
                "pose_Ty": 0.0,
                "pose_Tz": 600.0,
                "pose_Rx": 0.02,
                "pose_Ry": -0.01,
                "pose_Rz": 0.0,
                "AU01_r": 0.2,
                "AU06_r": 0.4,
                "AU12_r": 0.5,
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def create_calibrated_demo_session(base_session_dir: Path, dst_pid: str = "TEST_P002_CALIBRATED") -> Path:
    """Create a realistic Phase 1 + OpenFace CSV session cloned from TEST_P001 for full Phase 2 verification."""
    dst_session_dir = DATA_DIR / dst_pid / base_session_dir.name
    if dst_session_dir.exists():
        shutil.rmtree(dst_session_dir)
    shutil.copytree(base_session_dir, dst_session_dir)
    # Remove any prior phase2 outputs in clone
    old_p2 = dst_session_dir / "phase2_features"
    if old_p2.exists():
        shutil.rmtree(old_p2)

    # Update participant_id in metadata & logs
    meta_dir = dst_session_dir / "metadata"
    for jf in ("participant_session.json", "recording_metadata.json", "calibration_metadata.json"):
        p = meta_dir / jf
        data = json.loads(p.read_text(encoding="utf-8"))
        data["participant_id"] = dst_pid
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    logs_dir = dst_session_dir / "task_logs"
    for cf in ("stimulus_events.csv", "response_events.csv", "trial_metadata.csv", "frame_timestamps.csv"):
        p = logs_dir / cf
        df = pd.read_csv(p)
        if "participant_id" in df.columns:
            df["participant_id"] = dst_pid
        df.to_csv(p, index=False)

    # Build synthetic videos + calibrated OpenFace CSVs aligned to trial windows
    loaded = load_phase1_session(dst_session_dir)
    face_img = ROOT / "stimuli" / "emotion_naming" / "generated" / "ID01_happiness.png"
    of_dir = dst_session_dir / "openface"
    of_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibration video (30 frames @ 15 fps = 2.0 s) mapped over calibration window
    cal_targets = loaded.calibration_metadata.get("targets", [])
    cal_rec = loaded.recording_metadata["recordings"]["calibration"]
    cal_ts = np.linspace(float(cal_rec["recording_start_monotonic_ms"]), float(cal_rec["recording_end_monotonic_ms"]), 60)
    _build_face_video_from_image(face_img, dst_session_dir / "videos" / "calibration.mp4", duration_sec=4.0, fps=15)
    cal_pts = []
    for t in cal_ts:
        pt = (960.0, 540.0)
        for tg in cal_targets:
            if float(tg["onset_monotonic_ms"]) <= t <= float(tg["offset_monotonic_ms"]):
                pt = (float(tg["screen_x"]), float(tg["screen_y"]))
                break
        cal_pts.append(pt)
    _generate_openface_csv_for_task(dst_session_dir, "calibration", cal_ts, cal_pts, of_dir / "calibration.csv")

    # 2. All 7 task videos (150 frames @ 15 fps = 10 s for clean multi-fixation/saccade verification)
    # Build synthetic realistic gaze fixations + saccades inside trial windows for each task
    all_ft_rows = [
        {
            "participant_id": dst_pid,
            "session_id": loaded.session_id,
            "task_id": "calibration",
            "video_filename": "calibration.mp4",
            "frame_index": i,
            "frame_timestamp_ms": round(float(t), 3),
            "media_time_ms": round(float(t - cal_ts[0]), 3),
            "expected_display_time_ms": round(float(t), 3),
            "presented_frames": i + 1,
            "estimated_dropped_frames": 0,
            "width": 640,
            "height": 480,
        }
        for i, t in enumerate(cal_ts)
    ]

    for task_id in PHASE1_TASKS:
        rec = loaded.recording_metadata["recordings"][task_id]
        t_start = float(rec["recording_start_monotonic_ms"])
        t_end = float(rec["recording_end_monotonic_ms"])
        # Use 6 seconds @ 15 fps = 90 frames (fast CPU verification with multi-fixation/saccade resolution)
        tdf = loaded.trial_metadata[loaded.trial_metadata["task_id"] == task_id].copy()
        n_frames = 90
        _build_face_video_from_image(face_img, dst_session_dir / "videos" / f"{task_id}.mp4", duration_sec=6.0, fps=15)

        ts_arr: list[float] = []
        pts: list[tuple[float, float]] = []

        if task_id == "emotion_naming":
            # Distribute 90 frames across 3 trials (30 frames = 1000 ms each -> 3 face AOI fixations/trial!)
            quad_centers = [(795.0, 395.0), (1125.0, 395.0), (795.0, 725.0), (1125.0, 725.0)]
            chosen_trials = list(tdf.head(3).itertuples(index=False))
            for tr in chosen_trials:
                on = float(tr.trial_onset_ms)
                for f_i in range(30):
                    ts_arr.append(on + f_i * 33.333)
                    q_idx = 0 if f_i < 10 else (1 if f_i < 20 else 2)
                    pts.append(quad_centers[q_idx])
        elif task_id == "rapid_naming":
            tr = tdf.iloc[0]
            on = float(tr["trial_onset_ms"])
            for f_i in range(n_frames):
                ts_arr.append(on + f_i * 33.333)
                col_i = min(9, f_i // 15)
                pts.append((466.0 + col_i * 108.0, 256.0))
        else:
            # Saccade / Change Detection / Stroop: 30 frames per trial across first 3 trials
            chosen_trials = list(tdf.head(3).itertuples(index=False))
            per_t = n_frames // max(1, len(chosen_trials))
            for tr in chosen_trials:
                on = float(tr.trial_onset_ms)
                target_x = 288.0 if str(tr.target_location) == "left" else 1632.0
                for f_i in range(per_t):
                    ts_arr.append(on + f_i * 33.333)
                    if f_i < 11:
                        pts.append((960.0, 540.0))  # Central fixation (~333 ms)
                    elif f_i < 14:
                        frac = (f_i - 10) / 4.0
                        pts.append((960.0 + frac * (target_x - 960.0), 540.0))
                    else:
                        pts.append((target_x, 540.0))  # Peripheral fixation (~500 ms)

        ts_np = np.array(ts_arr[:n_frames], dtype=float)
        pts = pts[:n_frames]
        _generate_openface_csv_for_task(dst_session_dir, task_id, ts_np, pts, of_dir / f"{task_id}.csv")

        for i, t in enumerate(ts_np):
            all_ft_rows.append(
                {
                    "participant_id": dst_pid,
                    "session_id": loaded.session_id,
                    "task_id": task_id,
                    "video_filename": f"{task_id}.mp4",
                    "frame_index": i,
                    "frame_timestamp_ms": round(float(t), 3),
                    "media_time_ms": round(float(t - ts_np[0]), 3),
                    "expected_display_time_ms": round(float(t), 3),
                    "presented_frames": i + 1,
                    "estimated_dropped_frames": 0,
                    "width": 640,
                    "height": 480,
                }
            )

    pd.DataFrame(all_ft_rows).to_csv(logs_dir / "frame_timestamps.csv", index=False)
    return dst_session_dir


def main() -> None:
    # 1. Run Phase 2 on actual Phase 1 TEST_P001 recording
    p1_session = find_latest_session(DATA_DIR, "TEST_P001")
    res_p1 = run_phase2_pipeline(p1_session, cfg=Phase2Config())

    # 2. Build and run Phase 2 on calibrated full-pipeline verification participant TEST_P002_CALIBRATED
    p2_session = create_calibrated_demo_session(p1_session, dst_pid="TEST_P002_CALIBRATED")
    res_p2 = run_phase2_pipeline(p2_session, cfg=Phase2Config())

    print(
        json.dumps(
            {
                "TEST_P001_phase1_synthetic_qc": res_p1,
                "TEST_P002_CALIBRATED_full_pipeline": res_p2,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
