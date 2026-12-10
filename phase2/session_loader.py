"""Step 1: Load and validate Phase 1 participant session recordings, logs, and calibration data."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phase2.config import PHASE1_TASKS


@dataclass
class LoadedSession:
    participant_id: str
    session_id: str
    session_dir: Path
    participant_session: dict[str, Any]
    recording_metadata: dict[str, Any]
    calibration_metadata: dict[str, Any]
    task_configuration: dict[str, Any]
    stimulus_events: pd.DataFrame
    response_events: pd.DataFrame
    trial_metadata: pd.DataFrame
    frame_timestamps: pd.DataFrame
    video_paths: dict[str, Path]
    openface_csv_paths: dict[str, Path] = field(default_factory=dict)
    missing_inputs: list[str] = field(default_factory=list)


def _read_json_safe(path: Path, missing: list[str]) -> dict[str, Any]:
    if not path.exists():
        missing.append(f"Missing metadata file: {path.name}")
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv_safe(path: Path, missing: list[str]) -> pd.DataFrame:
    if not path.exists():
        missing.append(f"Missing log file: {path.name}")
        return pd.DataFrame()
    return pd.read_csv(path)


def find_latest_session(data_dir: Path, participant_id: str, session_id: str | None = None) -> Path:
    pdir = data_dir / participant_id
    if not pdir.exists():
        raise FileNotFoundError(f"Participant directory not found: {pdir}")
    if session_id:
        sdir = pdir / session_id
        if not sdir.exists():
            raise FileNotFoundError(f"Session directory not found: {sdir}")
        return sdir
    sessions = sorted([d for d in pdir.iterdir() if d.is_dir()], reverse=True)
    if not sessions:
        raise FileNotFoundError(f"No session directories found under {pdir}")
    return sessions[0]


def load_phase1_session(session_dir: Path) -> LoadedSession:
    """Load all Phase 1 videos, logs, calibration metadata, and configuration."""
    session_dir = Path(session_dir)
    if not session_dir.exists():
        raise FileNotFoundError(f"Session directory does not exist: {session_dir}")

    meta_dir = session_dir / "metadata"
    logs_dir = session_dir / "task_logs"
    videos_dir = session_dir / "videos"
    openface_dir = session_dir / "openface"

    missing: list[str] = []

    participant_session = _read_json_safe(meta_dir / "participant_session.json", missing)
    recording_metadata = _read_json_safe(meta_dir / "recording_metadata.json", missing)
    calibration_metadata = _read_json_safe(meta_dir / "calibration_metadata.json", missing)
    task_configuration = _read_json_safe(meta_dir / "task_configuration.json", missing)

    stimulus_events = _read_csv_safe(logs_dir / "stimulus_events.csv", missing)
    response_events = _read_csv_safe(logs_dir / "response_events.csv", missing)
    trial_metadata = _read_csv_safe(logs_dir / "trial_metadata.csv", missing)
    frame_timestamps = _read_csv_safe(logs_dir / "frame_timestamps.csv", missing)

    participant_id = participant_session.get("participant_id", session_dir.parent.name)
    session_id = participant_session.get("session_id", session_dir.name)

    video_paths: dict[str, Path] = {}
    all_keys = ["calibration"] + PHASE1_TASKS
    for key in all_keys:
        vpath = videos_dir / f"{key}.mp4"
        if vpath.exists() and vpath.stat().st_size > 0:
            video_paths[key] = vpath
        else:
            missing.append(f"Missing video: videos/{key}.mp4")

    # Detect any pre-exported OpenFace CSVs (e.g., data/<pid>/<sid>/openface/<task_id>.csv)
    openface_csv_paths: dict[str, Path] = {}
    if openface_dir.exists():
        for key in all_keys:
            for cand in (openface_dir / f"{key}.csv", openface_dir / key / f"{key}.csv"):
                if cand.exists() and cand.stat().st_size > 0:
                    openface_csv_paths[key] = cand
                    break

    return LoadedSession(
        participant_id=participant_id,
        session_id=session_id,
        session_dir=session_dir,
        participant_session=participant_session,
        recording_metadata=recording_metadata,
        calibration_metadata=calibration_metadata,
        task_configuration=task_configuration,
        stimulus_events=stimulus_events,
        response_events=response_events,
        trial_metadata=trial_metadata,
        frame_timestamps=frame_timestamps,
        video_paths=video_paths,
        openface_csv_paths=openface_csv_paths,
        missing_inputs=missing,
    )


def get_video_frame_timeline(
    session: LoadedSession,
    task_id: str,
    n_video_frames: int,
    video_fps: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map decoded video frame indices [0..n_video_frames-1] onto the shared monotonic clock (ms).

    Uses actual `frame_timestamps.csv` when exact frame count matches; otherwise aligns
    against `recording_metadata.json` start/end monotonic timestamps and reports any
    frame-count discrepancy in sync_info.
    """
    rec = session.recording_metadata.get("recordings", {}).get(task_id, {})
    rec_start = rec.get("recording_start_monotonic_ms")
    rec_end = rec.get("recording_end_monotonic_ms")

    ft_df = pd.DataFrame()
    if not session.frame_timestamps.empty and "task_id" in session.frame_timestamps.columns:
        ft_df = session.frame_timestamps[session.frame_timestamps["task_id"] == task_id].sort_values("frame_index")

    sync_info: dict[str, Any] = {
        "task_id": task_id,
        "decoded_video_frames": int(n_video_frames),
        "logged_frame_timestamps": int(len(ft_df)),
        "recording_start_monotonic_ms": rec_start,
        "recording_end_monotonic_ms": rec_end,
        "alignment_mode": "unknown",
        "timestamp_sync_ok": True,
        "notes": [],
    }

    if n_video_frames <= 0:
        sync_info["timestamp_sync_ok"] = False
        sync_info["notes"].append("Video contained 0 decodable frames.")
        return np.array([], dtype=float), sync_info

    # Case 1: Exact 1:1 per-frame monotonic timestamps logged by requestVideoFrameCallback
    if len(ft_df) == n_video_frames:
        sync_info["alignment_mode"] = "exact_logged_frame_timestamps"
        return ft_df["frame_timestamp_ms"].to_numpy(dtype=float), sync_info

    # Case 2: Logged timestamps exist with slight frame-count mismatch or subsampling
    if len(ft_df) >= 2:
        t0 = float(ft_df["frame_timestamp_ms"].iloc[0])
        t1 = float(ft_df["frame_timestamp_ms"].iloc[-1])
        sync_info["alignment_mode"] = "interpolated_across_logged_span"
        sync_info["notes"].append(
            f"Logged frame timestamps ({len(ft_df)}) != decoded video frames ({n_video_frames}); "
            f"mapped linearly across logged monotonic window [{t0:.1f}, {t1:.1f}] ms."
        )
        return np.linspace(t0, t1, n_video_frames, dtype=float), sync_info

    # Case 3: Fall back to recording_metadata start/end
    if rec_start is not None and rec_end is not None and float(rec_end) > float(rec_start):
        sync_info["alignment_mode"] = "recording_metadata_window"
        sync_info["notes"].append(
            "No per-frame rows in frame_timestamps.csv; aligned linearly across recording_metadata window."
        )
        return np.linspace(float(rec_start), float(rec_end), n_video_frames, dtype=float), sync_info

    # Case 4: Last resort — video FPS relative to recording_start or 0
    fps = video_fps if video_fps and video_fps > 0 else 30.0
    base = float(rec_start) if rec_start is not None else 0.0
    sync_info["alignment_mode"] = "fallback_fps_only"
    sync_info["timestamp_sync_ok"] = False
    sync_info["notes"].append("Missing logged frame timestamps & recording window; fell back to constant FPS.")
    return base + np.arange(n_video_frames, dtype=float) * (1000.0 / fps), sync_info


def assign_trials_to_timestamps(
    session: LoadedSession,
    task_id: str,
    timestamps_ms: np.ndarray,
) -> tuple[list[str], list[bool], list[str]]:
    """Assign each frame timestamp to its exact trial_id, is_practice, and condition."""
    n = len(timestamps_ms)
    trial_ids = ["INTER_TRIAL"] * n
    is_practice_list = [False] * n
    conditions = [""] * n

    if n == 0:
        return trial_ids, is_practice_list, conditions

    if task_id == "calibration":
        targets = session.calibration_metadata.get("targets", [])
        for i, t in enumerate(timestamps_ms):
            for tg in targets:
                on = tg.get("onset_monotonic_ms")
                off = tg.get("offset_monotonic_ms")
                if on is not None and off is not None and float(on) <= t <= float(off):
                    trial_ids[i] = f"CAL_{tg.get('point_index')}_{tg.get('point_id')}"
                    conditions[i] = str(tg.get("point_id", ""))
                    break
        return trial_ids, is_practice_list, conditions

    if session.trial_metadata.empty or "task_id" not in session.trial_metadata.columns:
        return trial_ids, is_practice_list, conditions

    tdf = session.trial_metadata[session.trial_metadata["task_id"] == task_id].copy()
    if tdf.empty:
        return trial_ids, is_practice_list, conditions

    # Build interval table
    intervals = []
    for _, row in tdf.iterrows():
        on = row.get("trial_onset_ms")
        off = row.get("trial_offset_ms")
        if pd.isna(on):
            on = row.get("stimulus_onset_ms")
        if pd.isna(off):
            off = row.get("stimulus_offset_ms")
        if pd.notna(on) and pd.notna(off):
            ip_val = row.get("is_practice", False)
            is_prac = str(ip_val).strip().lower() == "true"
            intervals.append(
                (
                    float(on),
                    float(off),
                    str(row.get("trial_id", "")),
                    is_prac,
                    str(row.get("condition", "")) if pd.notna(row.get("condition")) else "",
                )
            )

    for i, t in enumerate(timestamps_ms):
        for on, off, tid, is_prac, cond in intervals:
            if on <= t <= off:
                trial_ids[i] = tid
                is_practice_list[i] = is_prac
                conditions[i] = cond
                break

    return trial_ids, is_practice_list, conditions
