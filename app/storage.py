"""Session storage manager for videos, synchronized CSV task logs, and JSON metadata."""

from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, TASK_VIDEO_FILENAMES, get_effective_task_config
from app.models import (
    CalibrationMetadataRequest,
    FrameTimestampRecord,
    LogBatchRequest,
    ResponseEventRecord,
    SessionCreateRequest,
    SessionUpdateRequest,
    StimulusEventRecord,
    TrialMetadataRecord,
)

STIMULUS_EVENTS_COLUMNS = [
    "participant_id",
    "session_id",
    "task_id",
    "trial_id",
    "is_practice",
    "event_type",
    "stimulus_id",
    "stimulus_onset_ms",
    "stimulus_offset_ms",
    "frame_timestamp_ms",
    "utc_timestamp",
    "stimulus_x",
    "stimulus_y",
    "stimulus_w",
    "stimulus_h",
    "screen_w",
    "screen_h",
    "target_location",
    "correct_response",
    "participant_response",
    "response_timestamp_ms",
    "trial_completion_status",
    "metadata_json",
]

RESPONSE_EVENTS_COLUMNS = [
    "participant_id",
    "session_id",
    "task_id",
    "trial_id",
    "is_practice",
    "stimulus_id",
    "target_location",
    "correct_response",
    "participant_response",
    "is_correct",
    "stimulus_onset_ms",
    "response_timestamp_ms",
    "response_latency_ms",
    "frame_timestamp_ms",
    "utc_timestamp",
    "click_x",
    "click_y",
    "trial_completion_status",
    "metadata_json",
]

TRIAL_METADATA_COLUMNS = [
    "participant_id",
    "session_id",
    "task_id",
    "trial_id",
    "trial_index",
    "is_practice",
    "stimulus_id",
    "condition",
    "target_location",
    "trial_onset_ms",
    "trial_offset_ms",
    "stimulus_onset_ms",
    "stimulus_offset_ms",
    "fixation_onset_ms",
    "fixation_offset_ms",
    "correct_response",
    "participant_response",
    "response_timestamp_ms",
    "response_latency_ms",
    "trial_completion_status",
    "metadata_json",
]

FRAME_TIMESTAMPS_COLUMNS = [
    "participant_id",
    "session_id",
    "task_id",
    "video_filename",
    "frame_index",
    "frame_timestamp_ms",
    "media_time_ms",
    "expected_display_time_ms",
    "presented_frames",
    "estimated_dropped_frames",
    "width",
    "height",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


class SessionStorage:
    """Manages filesystem layout and atomic logging for recording sessions."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else DATA_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.Lock] = {}
        self._global_lock = threading.Lock()

    def _get_lock(self, key: str) -> threading.Lock:
        with self._global_lock:
            if key not in self._locks:
                self._locks[key] = threading.Lock()
            return self._locks[key]

    def session_dir(self, participant_id: str, session_id: str) -> Path:
        return self.base_dir / participant_id / session_id

    def _validate_session_exists(self, participant_id: str, session_id: str) -> Path:
        sdir = self.session_dir(participant_id, session_id)
        if not sdir.exists():
            raise FileNotFoundError(f"Session not found: {participant_id}/{session_id}")
        return sdir

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
        tmp.replace(path)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _init_csv(path: Path, columns: list[str]) -> None:
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(columns)
                fh.flush()

    def create_session(
        self,
        req: SessionCreateRequest,
        extra_task_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        session_id = now.strftime("S_%Y%m%d_%H%M%S_%f")[:-3]
        sdir = self.session_dir(req.participant_id, session_id)

        # Ensure uniqueness even under rapid automated creation
        suffix = 1
        while sdir.exists():
            session_id = f"{now.strftime('S_%Y%m%d_%H%M%S_%f')[:-3]}_{suffix}"
            sdir = self.session_dir(req.participant_id, session_id)
            suffix += 1

        videos_dir = sdir / "videos"
        logs_dir = sdir / "task_logs"
        meta_dir = sdir / "metadata"
        for d in (videos_dir, logs_dir, meta_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._init_csv(logs_dir / "stimulus_events.csv", STIMULUS_EVENTS_COLUMNS)
        self._init_csv(logs_dir / "response_events.csv", RESPONSE_EVENTS_COLUMNS)
        self._init_csv(logs_dir / "trial_metadata.csv", TRIAL_METADATA_COLUMNS)
        self._init_csv(logs_dir / "frame_timestamps.csv", FRAME_TIMESTAMPS_COLUMNS)

        effective_config = get_effective_task_config(req.task_config_overrides)
        if extra_task_config:
            effective_config["resolved_stimuli"] = extra_task_config

        server_mono_ns = time.perf_counter_ns()
        created_utc = now.isoformat()

        participant_session = {
            "participant_id": req.participant_id,
            "session_id": session_id,
            "phase": "PHASE_1_RECORDING_ONLY",
            "status": "active",
            "created_utc": created_utc,
            "updated_utc": created_utc,
            "experimenter_notes": req.experimenter_notes,
            "screen": {
                "width": req.screen_width,
                "height": req.screen_height,
                "device_pixel_ratio": req.device_pixel_ratio,
            },
            "browser_user_agent": req.browser_user_agent,
            "clock_reference": {
                "monotonic_clock_source": "browser_performance_now_ms",
                "client_time_origin_epoch_ms": req.client_time_origin_epoch_ms,
                "client_session_start_monotonic_ms": req.client_monotonic_now_ms,
                "server_session_start_perf_counter_ns": server_mono_ns,
                "server_session_start_utc": created_utc,
                "sync_samples": [],
            },
            "camera_checklist": req.camera_checklist,
            "completed_tasks": [],
            "incomplete_reason": "",
            "storage_path": str(sdir),
        }

        recording_metadata = {
            "participant_id": req.participant_id,
            "session_id": session_id,
            "expected_task_videos": {k: v for k, v in TASK_VIDEO_FILENAMES.items() if k != "calibration"},
            "calibration_video": TASK_VIDEO_FILENAMES["calibration"],
            "recordings": {},
        }

        calibration_metadata = {
            "participant_id": req.participant_id,
            "session_id": session_id,
            "completed": False,
            "grid_type": effective_config["calibration"]["grid_type"],
            "targets": [],
            "note": "Calibration not yet recorded.",
        }

        self._write_json(meta_dir / "participant_session.json", participant_session)
        self._write_json(meta_dir / "recording_metadata.json", recording_metadata)
        self._write_json(meta_dir / "calibration_metadata.json", calibration_metadata)
        self._write_json(meta_dir / "task_configuration.json", effective_config)

        return {
            "participant_id": req.participant_id,
            "session_id": session_id,
            "session_dir": str(sdir),
            "participant_session": participant_session,
            "task_configuration": effective_config,
        }

    def get_session(self, participant_id: str, session_id: str) -> dict[str, Any]:
        sdir = self._validate_session_exists(participant_id, session_id)
        meta_dir = sdir / "metadata"
        return {
            "participant_session": self._read_json(meta_dir / "participant_session.json"),
            "recording_metadata": self._read_json(meta_dir / "recording_metadata.json"),
            "calibration_metadata": self._read_json(meta_dir / "calibration_metadata.json"),
            "task_configuration": self._read_json(meta_dir / "task_configuration.json"),
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not self.base_dir.exists():
            return results
        for pdir in sorted(self.base_dir.iterdir()):
            if not pdir.is_dir():
                continue
            for sdir in sorted(pdir.iterdir(), reverse=True):
                meta_file = sdir / "metadata" / "participant_session.json"
                rec_file = sdir / "metadata" / "recording_metadata.json"
                if meta_file.exists():
                    try:
                        ps = self._read_json(meta_file)
                        rec = self._read_json(rec_file) if rec_file.exists() else {}
                        results.append(
                            {
                                "participant_id": ps.get("participant_id", pdir.name),
                                "session_id": ps.get("session_id", sdir.name),
                                "status": ps.get("status", "unknown"),
                                "created_utc": ps.get("created_utc", ""),
                                "completed_tasks": ps.get("completed_tasks", []),
                                "recorded_videos": list(rec.get("recordings", {}).keys()),
                            }
                        )
                    except Exception:
                        continue
        return results

    def update_session(self, participant_id: str, session_id: str, req: SessionUpdateRequest) -> dict[str, Any]:
        sdir = self._validate_session_exists(participant_id, session_id)
        lock = self._get_lock(f"{participant_id}/{session_id}")
        with lock:
            meta_path = sdir / "metadata" / "participant_session.json"
            data = self._read_json(meta_path)
            if req.status is not None:
                data["status"] = req.status
            if req.completed_tasks is not None:
                # Preserve order, deduplicate
                merged = list(dict.fromkeys(data.get("completed_tasks", []) + req.completed_tasks))
                data["completed_tasks"] = merged
            if req.incomplete_reason is not None:
                data["incomplete_reason"] = req.incomplete_reason
            if req.experimenter_notes is not None:
                data["experimenter_notes"] = req.experimenter_notes
            if req.camera_checklist is not None:
                data["camera_checklist"] = req.camera_checklist
            data["updated_utc"] = utc_now_iso()
            self._write_json(meta_path, data)
            return data

    def record_clock_sync(
        self,
        participant_id: str,
        session_id: str,
        client_send_monotonic_ms: float,
        client_time_origin_epoch_ms: float,
    ) -> dict[str, Any]:
        server_recv_ns = time.perf_counter_ns()
        server_utc = utc_now_iso()
        sample = {
            "client_send_monotonic_ms": client_send_monotonic_ms,
            "client_time_origin_epoch_ms": client_time_origin_epoch_ms,
            "server_perf_counter_ns": server_recv_ns,
            "server_utc": server_utc,
        }
        sdir = self._validate_session_exists(participant_id, session_id)
        lock = self._get_lock(f"{participant_id}/{session_id}")
        with lock:
            meta_path = sdir / "metadata" / "participant_session.json"
            data = self._read_json(meta_path)
            samples = data.setdefault("clock_reference", {}).setdefault("sync_samples", [])
            samples.append(sample)
            if len(samples) > 100:
                del samples[:-100]
            self._write_json(meta_path, data)
        return sample

    def append_logs(self, participant_id: str, session_id: str, batch: LogBatchRequest) -> dict[str, int]:
        sdir = self._validate_session_exists(participant_id, session_id)
        logs_dir = sdir / "task_logs"
        lock = self._get_lock(f"{participant_id}/{session_id}")
        counts = {
            "stimulus_events": 0,
            "response_events": 0,
            "trial_metadata": 0,
            "frame_timestamps": 0,
        }

        with lock:
            if batch.stimulus_events:
                with (logs_dir / "stimulus_events.csv").open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    for ev in batch.stimulus_events:
                        writer.writerow(self._stimulus_row(participant_id, session_id, ev))
                    fh.flush()
                counts["stimulus_events"] = len(batch.stimulus_events)

            if batch.response_events:
                with (logs_dir / "response_events.csv").open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    for ev in batch.response_events:
                        writer.writerow(self._response_row(participant_id, session_id, ev))
                    fh.flush()
                counts["response_events"] = len(batch.response_events)

            if batch.trial_metadata:
                with (logs_dir / "trial_metadata.csv").open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    for tr in batch.trial_metadata:
                        writer.writerow(self._trial_row(participant_id, session_id, tr))
                    fh.flush()
                counts["trial_metadata"] = len(batch.trial_metadata)

            if batch.frame_timestamps:
                with (logs_dir / "frame_timestamps.csv").open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    for fr in batch.frame_timestamps:
                        writer.writerow(self._frame_row(participant_id, session_id, fr))
                    fh.flush()
                counts["frame_timestamps"] = len(batch.frame_timestamps)

        return counts

    def save_calibration_metadata(
        self,
        participant_id: str,
        session_id: str,
        req: CalibrationMetadataRequest,
    ) -> dict[str, Any]:
        sdir = self._validate_session_exists(participant_id, session_id)
        lock = self._get_lock(f"{participant_id}/{session_id}")
        payload = {
            "participant_id": participant_id,
            "session_id": session_id,
            "saved_utc": utc_now_iso(),
            **req.model_dump(),
        }
        with lock:
            self._write_json(sdir / "metadata" / "calibration_metadata.json", payload)
        return payload

    def record_video_metadata(
        self,
        participant_id: str,
        session_id: str,
        task_id: str,
        entry: dict[str, Any],
    ) -> dict[str, Any]:
        sdir = self._validate_session_exists(participant_id, session_id)
        lock = self._get_lock(f"{participant_id}/{session_id}")
        with lock:
            rec_path = sdir / "metadata" / "recording_metadata.json"
            data = self._read_json(rec_path)
            data.setdefault("recordings", {})[task_id] = entry
            data["updated_utc"] = utc_now_iso()
            self._write_json(rec_path, data)
            return data

    @staticmethod
    def _stimulus_row(pid: str, sid: str, ev: StimulusEventRecord) -> list[str]:
        return [
            pid,
            sid,
            ev.task_id,
            ev.trial_id,
            _safe_str(ev.is_practice),
            ev.event_type,
            ev.stimulus_id,
            _safe_str(ev.stimulus_onset_ms),
            _safe_str(ev.stimulus_offset_ms),
            _safe_str(ev.frame_timestamp_ms),
            ev.utc_timestamp or utc_now_iso(),
            _safe_str(ev.stimulus_x),
            _safe_str(ev.stimulus_y),
            _safe_str(ev.stimulus_w),
            _safe_str(ev.stimulus_h),
            _safe_str(ev.screen_w),
            _safe_str(ev.screen_h),
            ev.target_location,
            ev.correct_response,
            ev.participant_response,
            _safe_str(ev.response_timestamp_ms),
            ev.trial_completion_status,
            json.dumps(ev.metadata, ensure_ascii=False) if ev.metadata else "{}",
        ]

    @staticmethod
    def _response_row(pid: str, sid: str, ev: ResponseEventRecord) -> list[str]:
        return [
            pid,
            sid,
            ev.task_id,
            ev.trial_id,
            _safe_str(ev.is_practice),
            ev.stimulus_id,
            ev.target_location,
            ev.correct_response,
            ev.participant_response,
            _safe_str(ev.is_correct),
            _safe_str(ev.stimulus_onset_ms),
            _safe_str(ev.response_timestamp_ms),
            _safe_str(ev.response_latency_ms),
            _safe_str(ev.frame_timestamp_ms),
            ev.utc_timestamp or utc_now_iso(),
            _safe_str(ev.click_x),
            _safe_str(ev.click_y),
            ev.trial_completion_status,
            json.dumps(ev.metadata, ensure_ascii=False) if ev.metadata else "{}",
        ]

    @staticmethod
    def _trial_row(pid: str, sid: str, tr: TrialMetadataRecord) -> list[str]:
        return [
            pid,
            sid,
            tr.task_id,
            tr.trial_id,
            _safe_str(tr.trial_index),
            _safe_str(tr.is_practice),
            tr.stimulus_id,
            tr.condition,
            tr.target_location,
            _safe_str(tr.trial_onset_ms),
            _safe_str(tr.trial_offset_ms),
            _safe_str(tr.stimulus_onset_ms),
            _safe_str(tr.stimulus_offset_ms),
            _safe_str(tr.fixation_onset_ms),
            _safe_str(tr.fixation_offset_ms),
            tr.correct_response,
            tr.participant_response,
            _safe_str(tr.response_timestamp_ms),
            _safe_str(tr.response_latency_ms),
            tr.trial_completion_status,
            json.dumps(tr.metadata, ensure_ascii=False) if tr.metadata else "{}",
        ]

    @staticmethod
    def _frame_row(pid: str, sid: str, fr: FrameTimestampRecord) -> list[str]:
        return [
            pid,
            sid,
            fr.task_id,
            fr.video_filename,
            _safe_str(fr.frame_index),
            _safe_str(fr.frame_timestamp_ms),
            _safe_str(fr.media_time_ms),
            _safe_str(fr.expected_display_time_ms),
            _safe_str(fr.presented_frames),
            _safe_str(fr.estimated_dropped_frames),
            _safe_str(fr.width),
            _safe_str(fr.height),
        ]
