"""Build and run a real human-face Phase 1 session through live OpenFace 2.2.0 + MediaPipe + EmoNet.

Uses real human face video frames from tools/openface/samples/2015-10-15-15-14.avi
converted into calibration.mp4 + all 7 task .mp4 videos, with NO pre-exported OpenFace CSVs,
so Phase 2 invokes tools/openface/FeatureExtraction.exe LIVE on every video!
"""

from __future__ import annotations

import json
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


def _slice_real_face_mp4(src_video: Path, out_mp4: Path, start_sec: float, duration_sec: float) -> int:
    """Slice a real human face segment into a standard 30 fps H.264 MP4 and return frame count."""
    import cv2

    ffmpeg = get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-ss",
        str(start_sec),
        "-i",
        str(src_video),
        "-t",
        str(duration_sec),
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    cap = cv2.VideoCapture(str(out_mp4))
    cnt = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        cnt += 1
    cap.release()
    return cnt


def build_live_openface_session(dst_pid: str = "TEST_P003_LIVE_OPENFACE") -> Path:
    base_session = find_latest_session(DATA_DIR, "TEST_P001")
    src_face_video = ROOT / "tools" / "openface" / "samples" / "2015-10-15-15-14.avi"
    if not src_face_video.exists():
        raise FileNotFoundError(f"OpenFace sample video missing: {src_face_video}")

    dst_session = DATA_DIR / dst_pid / "S_LIVE_OPENFACE"
    if dst_session.exists():
        shutil.rmtree(dst_session)
    shutil.copytree(base_session, dst_session)

    # Remove any prior phase2 outputs or openface folder (force LIVE FeatureExtraction.exe!)
    for sub in ("phase2_features", "openface"):
        p = dst_session / sub
        if p.exists():
            shutil.rmtree(p)

    # Update participant_id / session_id in metadata & logs
    meta_dir = dst_session / "metadata"
    for jf in ("participant_session.json", "recording_metadata.json", "calibration_metadata.json"):
        p = meta_dir / jf
        d = json.loads(p.read_text(encoding="utf-8"))
        d["participant_id"] = dst_pid
        d["session_id"] = "S_LIVE_OPENFACE"
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")

    logs_dir = dst_session / "task_logs"
    for cf in ("stimulus_events.csv", "response_events.csv", "trial_metadata.csv"):
        p = logs_dir / cf
        df = pd.read_csv(p)
        if "participant_id" in df.columns:
            df["participant_id"] = dst_pid
        if "session_id" in df.columns:
            df["session_id"] = "S_LIVE_OPENFACE"
        df.to_csv(p, index=False)

    loaded = load_phase1_session(dst_session)
    all_ft_rows = []

    # 1. Calibration video: 4.0 seconds (120 frames) of real human face moving gaze across screen
    cal_mp4 = dst_session / "videos" / "calibration.mp4"
    n_cal = _slice_real_face_mp4(src_face_video, cal_mp4, start_sec=0.0, duration_sec=4.0)
    cal_rec = loaded.recording_metadata["recordings"]["calibration"]
    cal_ts = np.linspace(
        float(cal_rec["recording_start_monotonic_ms"]),
        float(cal_rec["recording_end_monotonic_ms"]),
        n_cal,
    )
    for i, t in enumerate(cal_ts):
        all_ft_rows.append(
            {
                "participant_id": dst_pid,
                "session_id": "S_LIVE_OPENFACE",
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
        )

    # 2. All 7 task videos: 2.5 seconds (~75 frames @ 30 fps) of real human face per task
    # Mapped cleanly onto actual 33.33 ms timestamps spanning the first 2-3 trials of each task
    offsets = [2.0, 4.5, 7.0, 9.5, 12.0, 14.5, 17.0]
    for task_id, start_s in zip(PHASE1_TASKS, offsets):
        mp4_path = dst_session / "videos" / f"{task_id}.mp4"
        n_f = _slice_real_face_mp4(src_face_video, mp4_path, start_sec=start_s, duration_sec=2.5)
        tdf = loaded.trial_metadata[loaded.trial_metadata["task_id"] == task_id].copy()

        # Align the 75 real 30 fps frames across the first trial(s) so actual dt == 33.33 ms
        first_on = float(tdf.iloc[0]["trial_onset_ms"]) if not tdf.empty else 0.0
        ts_np = first_on + np.arange(n_f, dtype=float) * (1000.0 / 30.0)

        for i, t in enumerate(ts_np):
            all_ft_rows.append(
                {
                    "participant_id": dst_pid,
                    "session_id": "S_LIVE_OPENFACE",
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
    return dst_session


def main() -> None:
    verify_dir = ROOT / "tools" / "openface" / "_verify_out"
    if verify_dir.exists():
        shutil.rmtree(verify_dir, ignore_errors=True)

    sdir = build_live_openface_session()
    # Run with default Phase2Config() -> auto-discovers tools/openface/FeatureExtraction.exe!
    # Note: the sample video was not actually looking at our 5 calibration corners, so we inspect
    # the real LOTO calibration error transparently without faking calibration!
    res = run_phase2_pipeline(session_dir=sdir, cfg=Phase2Config())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
