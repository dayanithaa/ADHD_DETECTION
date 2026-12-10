"""FastAPI application for Phase 1 Task-Based ADHD Research Recording System."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    DEFAULT_TASK_CONFIGURATION,
    STATIC_DIR,
    STIMULI_DIR,
    TASK_VIDEO_FILENAMES,
    get_effective_task_config,
)
from app.models import (
    CalibrationMetadataRequest,
    ClockSyncRequest,
    LogBatchRequest,
    SessionCreateRequest,
    SessionUpdateRequest,
    TaskId,
)
from app.stimuli_catalog import (
    build_rapid_naming_grid,
    ensure_change_detection_assets,
    ensure_emotion_naming_assets,
)
from app.storage import SessionStorage, utc_now_iso
from app.video_processor import get_ffmpeg_exe, save_and_normalize_mp4


def create_app(data_dir: Path | None = None) -> FastAPI:
    storage = SessionStorage(base_dir=data_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Ensure base stimulus assets exist on startup
        STIMULI_DIR.mkdir(parents=True, exist_ok=True)
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        ensure_change_detection_assets()
        ensure_emotion_naming_assets()
        yield

    app = FastAPI(
        title="ADHD Research Task-Based Recording System (Phase 1)",
        description="Synchronized task presentation, webcam recording, and event logging system.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "phase": "PHASE_1_RECORDING_ONLY",
            "server_utc": utc_now_iso(),
            "server_perf_counter_ns": time.perf_counter_ns(),
            "ffmpeg_available": bool(get_ffmpeg_exe()),
        }

    @app.get("/api/config/default")
    def get_default_config() -> dict[str, Any]:
        return DEFAULT_TASK_CONFIGURATION

    @app.get("/api/stimuli")
    def get_stimuli(
        emotion_trials: int = 10,
        emotion_practice: int = 2,
        rapid_naming_seed: int = 20260810,
    ) -> dict[str, Any]:
        return {
            "change_detection": ensure_change_detection_assets(),
            "rapid_naming": build_rapid_naming_grid(seed=rapid_naming_seed),
            "emotion_naming": ensure_emotion_naming_assets(
                trial_count=emotion_trials,
                practice_trials=emotion_practice,
            ),
        }

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"sessions": storage.list_sessions()}

    @app.post("/api/sessions")
    def create_session(req: SessionCreateRequest) -> dict[str, Any]:
        eff = get_effective_task_config(req.task_config_overrides)
        em_cfg = eff["tasks"]["emotion_naming"]
        rn_cfg = eff["tasks"]["rapid_naming"]

        stimuli_bundle = {
            "change_detection": ensure_change_detection_assets(),
            "rapid_naming": build_rapid_naming_grid(
                rows=rn_cfg.get("rows", 5),
                cols=rn_cfg.get("cols", 10),
                shapes=rn_cfg.get("shapes"),
                colors=rn_cfg.get("colors"),
                seed=rn_cfg.get("fixed_grid_seed", 20260810),
            ),
            "emotion_naming": ensure_emotion_naming_assets(
                trial_count=em_cfg.get("trial_count", 10),
                practice_trials=em_cfg.get("practice_trials", 2),
            ),
        }

        created = storage.create_session(req, extra_task_config=stimuli_bundle)
        created["stimuli"] = stimuli_bundle
        return created

    @app.get("/api/sessions/{participant_id}/{session_id}")
    def get_session(participant_id: str, session_id: str) -> dict[str, Any]:
        try:
            return storage.get_session(participant_id, session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/sessions/{participant_id}/{session_id}")
    def update_session(participant_id: str, session_id: str, req: SessionUpdateRequest) -> dict[str, Any]:
        try:
            return storage.update_session(participant_id, session_id, req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{participant_id}/{session_id}/clock-sync")
    def clock_sync(participant_id: str, session_id: str, req: ClockSyncRequest) -> dict[str, Any]:
        try:
            return storage.record_clock_sync(
                participant_id=participant_id,
                session_id=session_id,
                client_send_monotonic_ms=req.client_send_monotonic_ms,
                client_time_origin_epoch_ms=req.client_time_origin_epoch_ms,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{participant_id}/{session_id}/logs")
    def append_logs(participant_id: str, session_id: str, batch: LogBatchRequest) -> dict[str, Any]:
        try:
            counts = storage.append_logs(participant_id, session_id, batch)
            return {"status": "ok", "written": counts}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{participant_id}/{session_id}/calibration")
    def save_calibration(
        participant_id: str,
        session_id: str,
        req: CalibrationMetadataRequest,
    ) -> dict[str, Any]:
        try:
            saved = storage.save_calibration_metadata(participant_id, session_id, req)
            return {"status": "ok", "calibration_metadata": saved}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions/{participant_id}/{session_id}/videos/{task_id}")
    async def upload_task_video(
        participant_id: str,
        session_id: str,
        task_id: TaskId,
        video: UploadFile = File(...),
        metadata_json: str = Form(default="{}"),
    ) -> dict[str, Any]:
        try:
            sdir = storage.session_dir(participant_id, session_id)
            if not sdir.exists():
                raise FileNotFoundError(f"Session not found: {participant_id}/{session_id}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            client_meta = json.loads(metadata_json) if metadata_json else {}
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid metadata_json: {exc}") from exc

        raw_bytes = await video.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        video_filename = TASK_VIDEO_FILENAMES[task_id]
        target_path = sdir / "videos" / video_filename

        try:
            probe = save_and_normalize_mp4(
                raw_bytes=raw_bytes,
                target_mp4_path=target_path,
                mime_type=client_meta.get("mime_type") or video.content_type or "",
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to process video: {exc}") from exc

        entry = {
            "task_id": task_id,
            "video_filename": video_filename,
            "relative_path": f"videos/{video_filename}",
            "saved_utc": utc_now_iso(),
            "recording_start_monotonic_ms": client_meta.get("recording_start_monotonic_ms"),
            "recording_end_monotonic_ms": client_meta.get("recording_end_monotonic_ms"),
            "recording_start_utc": client_meta.get("recording_start_utc", ""),
            "recording_end_utc": client_meta.get("recording_end_utc", ""),
            "duration_ms": client_meta.get("duration_ms"),
            "reported_fps": client_meta.get("reported_fps"),
            "measured_fps": client_meta.get("measured_fps"),
            "requested_width": client_meta.get("requested_width"),
            "requested_height": client_meta.get("requested_height"),
            "actual_width": probe.get("width") or client_meta.get("actual_width"),
            "actual_height": probe.get("height") or client_meta.get("actual_height"),
            "total_frames_logged": client_meta.get("total_frames_logged", 0),
            "presented_frames": client_meta.get("presented_frames"),
            "estimated_dropped_frames": client_meta.get("estimated_dropped_frames"),
            "camera_mode": client_meta.get("camera_mode", "webcam"),
            "camera_device_label": client_meta.get("camera_device_label", ""),
            "is_incomplete_recording": bool(client_meta.get("is_incomplete_recording", False)),
            "mp4_probe": probe,
        }

        storage.record_video_metadata(participant_id, session_id, task_id, entry)
        return {"status": "ok", "recording": entry}

    # Static assets & UI
    STIMULI_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/stimuli", StaticFiles(directory=str(STIMULI_DIR)), name="stimuli")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_path))

    return app


app = create_app()
