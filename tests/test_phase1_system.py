"""Comprehensive Phase 1 test suite covering configuration, stimuli, API, MP4 pipeline, and logs."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import DEFAULT_TASK_CONFIGURATION, PROJECT_ROOT, TASK_ORDER, TASK_VIDEO_FILENAMES
from app.main import create_app
from app.stimuli_catalog import (
    EMOTION_CATEGORIES,
    build_rapid_naming_grid,
    ensure_change_detection_assets,
    ensure_emotion_naming_assets,
)
from app.video_processor import get_ffmpeg_exe, probe_mp4


def _make_sample_video_bytes(fmt: str = "mp4", duration_sec: float = 0.8) -> bytes:
    """Create a real playable synthetic video clip via bundled ffmpeg for testing uploads."""
    import tempfile

    ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmpd:
        out_path = Path(tmpd) / f"clip.{fmt}"
        if fmt == "webm":
            cmd = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration_sec}:size=320x240:rate=15",
                "-c:v",
                "libvpx",
                "-deadline",
                "realtime",
                "-cpu-used",
                "8",
                str(out_path),
            ]
        else:
            cmd = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration_sec}:size=320x240:rate=15",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
        data = out_path.read_bytes()
        assert len(data) > 500
        return data


def test_paper_aligned_default_configuration():
    tasks = DEFAULT_TASK_CONFIGURATION["tasks"]
    assert tasks["prosaccade"]["trial_count"] == 30
    assert tasks["prosaccade"]["fixation_duration_ms"] == 1000
    assert tasks["prosaccade"]["gap_duration_ms"] == 200

    assert tasks["antisaccade"]["trial_count"] == 48
    assert tasks["antisaccade"]["inter_trial_interval_ms"] == 5000
    assert tasks["antisaccade"]["show_correct_answer_during_trial"] is False

    assert tasks["memory_guided_saccade"]["trial_count"] == 36
    assert tasks["memory_guided_saccade"]["initial_fixation_ms"] == 1000
    assert tasks["memory_guided_saccade"]["target_flash_ms"] == 500
    assert tasks["memory_guided_saccade"]["memory_delay_ms"] == 1000

    assert tasks["change_detection"]["trial_count"] == 15
    assert tasks["change_detection"]["image1_duration_ms"] == 240
    assert tasks["change_detection"]["blank_duration_ms"] == 80
    assert tasks["change_detection"]["image2_duration_ms"] == 240
    assert tasks["change_detection"]["incorrect_timeout_ms"] == 20000

    # Stroop editable presets reflecting documented 40 vs 100 discrepancy
    assert "40_trials_20c_20i" in tasks["stroop"]["available_presets"]
    assert "100_trials_50c_50i" in tasks["stroop"]["available_presets"]
    assert tasks["stroop"]["max_stimulus_duration_ms"] == 5000
    assert tasks["stroop"]["fixation_interval_ms"] == 2000

    assert tasks["rapid_naming"]["rows"] == 5
    assert tasks["rapid_naming"]["cols"] == 10
    assert tasks["rapid_naming"]["total_items"] == 50
    assert set(tasks["rapid_naming"]["shapes"]) == {"triangle", "circle", "square"}
    assert set(tasks["rapid_naming"]["colors"]) == {"yellow", "green", "blue"}

    assert set(tasks["emotion_naming"]["emotions"]) == set(EMOTION_CATEGORIES)
    assert tasks["emotion_naming"]["faces_per_trial"] == 4
    assert tasks["emotion_naming"]["separate_stimulus_and_participant_expression"] is True


def test_documented_stimulus_sets():
    cd = ensure_change_detection_assets()
    assert len(cd["trial_pairs"]) == 15
    categories = [p["difference_category"] for p in cd["trial_pairs"]]
    assert categories.count("color") == 5
    assert categories.count("location") == 5
    assert categories.count("presence_absence") == 5
    for pair in cd["trial_pairs"]:
        a_path = PROJECT_ROOT / pair["image_a_url"].lstrip("/")
        b_path = PROJECT_ROOT / pair["image_b_url"].lstrip("/")
        assert a_path.exists() and a_path.stat().st_size > 1000
        assert b_path.exists() and b_path.stat().st_size > 1000

    rn = build_rapid_naming_grid()
    assert rn["rows"] == 5 and rn["cols"] == 10 and len(rn["items"]) == 50
    for item in rn["items"]:
        assert item["shape"] in {"triangle", "circle", "square"}
        assert item["color"] in {"yellow", "green", "blue"}

    em = ensure_emotion_naming_assets(trial_count=10, practice_trials=2)
    assert len(em["trials"]) == 10
    target_counts = {e: 0 for e in EMOTION_CATEGORIES}
    for tr in em["trials"]:
        assert len(tr["faces"]) == 4
        # Every trial displays 4 DIFFERENT emotions simultaneously
        shown = [f["stimulus_emotion"] for f in tr["faces"]]
        assert len(set(shown)) == 4
        assert tr["target_emotion"] in shown
        target_counts[tr["target_emotion"]] += 1
        for f in tr["faces"]:
            fpath = PROJECT_ROOT / f["image_url"].lstrip("/")
            assert fpath.exists() and fpath.stat().st_size > 1000
    assert all(c == 2 for c in target_counts.values())


def test_session_lifecycle_editable_stroop_and_video_uploads(tmp_path: Path):
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        # Health & frontend check
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["ffmpeg_available"] is True

        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "PHASE 1: RECORDING ONLY" in r_idx.text

        # Create session with editable Stroop override (40 trials: 20C + 20I)
        r_create = client.post(
            "/api/sessions",
            json={
                "participant_id": "TEST_UNIT_01",
                "experimenter_notes": "Unit test session",
                "screen_width": 1920,
                "screen_height": 1080,
                "device_pixel_ratio": 1.0,
                "client_time_origin_epoch_ms": 1765370000000.0,
                "client_monotonic_now_ms": 100.5,
                "task_config_overrides": {
                    "tasks": {
                        "stroop": {
                            "preset": "40_trials_20c_20i",
                            "congruent_trials": 20,
                            "incongruent_trials": 20,
                            "total_trials": 40,
                        }
                    }
                },
            },
        )
        assert r_create.status_code == 200
        created = r_create.json()
        pid = created["participant_id"]
        sid = created["session_id"]
        sdir = tmp_path / pid / sid

        # Verify Stroop override persisted in task_configuration.json
        cfg_saved = json.loads((sdir / "metadata" / "task_configuration.json").read_text(encoding="utf-8"))
        assert cfg_saved["tasks"]["stroop"]["total_trials"] == 40
        assert cfg_saved["tasks"]["stroop"]["congruent_trials"] == 20
        assert cfg_saved["tasks"]["stroop"]["incongruent_trials"] == 20

        # Clock sync
        r_sync = client.post(
            f"/api/sessions/{pid}/{sid}/clock-sync",
            json={"client_send_monotonic_ms": 250.0, "client_time_origin_epoch_ms": 1765370000000.0},
        )
        assert r_sync.status_code == 200

        # Save calibration metadata
        r_cal = client.post(
            f"/api/sessions/{pid}/{sid}/calibration",
            json={
                "grid_type": "5-point",
                "screen_width": 1920,
                "screen_height": 1080,
                "calibration_start_ms": 1000.0,
                "calibration_end_ms": 11200.0,
                "completed": True,
                "targets": [
                    {
                        "point_index": 1,
                        "point_id": "C",
                        "norm_x": 0.5,
                        "norm_y": 0.5,
                        "screen_x": 960.0,
                        "screen_y": 540.0,
                        "onset_monotonic_ms": 1050.0,
                        "offset_monotonic_ms": 3050.0,
                        "frame_timestamp_ms": 1048.2,
                    }
                ],
            },
        )
        assert r_cal.status_code == 200

        # Append synchronized logs
        r_logs = client.post(
            f"/api/sessions/{pid}/{sid}/logs",
            json={
                "stimulus_events": [
                    {
                        "task_id": "prosaccade",
                        "trial_id": "PS_01",
                        "event_type": "peripheral_target",
                        "stimulus_id": "animal_bear",
                        "stimulus_onset_ms": 2200.5,
                        "stimulus_offset_ms": 3200.5,
                        "frame_timestamp_ms": 2198.0,
                        "target_location": "left",
                        "correct_response": "left",
                        "trial_completion_status": "completed",
                    }
                ],
                "response_events": [
                    {
                        "task_id": "stroop",
                        "trial_id": "ST_001",
                        "stimulus_id": "stroop_word-red_rect-blue",
                        "correct_response": "blue",
                        "participant_response": "blue",
                        "is_correct": True,
                        "stimulus_onset_ms": 5000.0,
                        "response_timestamp_ms": 5620.4,
                        "response_latency_ms": 620.4,
                        "frame_timestamp_ms": 5615.0,
                        "trial_completion_status": "completed",
                    }
                ],
                "trial_metadata": [
                    {
                        "task_id": "prosaccade",
                        "trial_id": "PS_01",
                        "trial_index": 1,
                        "stimulus_id": "animal_bear",
                        "condition": "gap",
                        "target_location": "left",
                        "trial_onset_ms": 1000.0,
                        "trial_offset_ms": 3200.5,
                        "stimulus_onset_ms": 2200.5,
                        "stimulus_offset_ms": 3200.5,
                        "correct_response": "left",
                        "trial_completion_status": "completed",
                    }
                ],
                "frame_timestamps": [
                    {
                        "task_id": "prosaccade",
                        "video_filename": "prosaccade.mp4",
                        "frame_index": 0,
                        "frame_timestamp_ms": 1000.0,
                        "media_time_ms": 0.0,
                        "presented_frames": 1,
                        "estimated_dropped_frames": 0,
                        "width": 320,
                        "height": 240,
                    }
                ],
            },
        )
        assert r_logs.status_code == 200
        assert r_logs.json()["written"]["stimulus_events"] == 1

        # Upload MP4 video directly AND WebM video (converted automatically to playable MP4)
        mp4_bytes = _make_sample_video_bytes("mp4", duration_sec=0.8)
        webm_bytes = _make_sample_video_bytes("webm", duration_sec=0.8)

        r_up1 = client.post(
            f"/api/sessions/{pid}/{sid}/videos/prosaccade",
            files={"video": ("prosaccade.mp4", mp4_bytes, "video/mp4")},
            data={
                "metadata_json": json.dumps(
                    {
                        "mime_type": "video/mp4",
                        "recording_start_monotonic_ms": 1000.0,
                        "recording_end_monotonic_ms": 1800.0,
                        "duration_ms": 800.0,
                        "reported_fps": 15,
                        "measured_fps": 15.0,
                        "total_frames_logged": 12,
                        "is_incomplete_recording": False,
                    }
                )
            },
        )
        assert r_up1.status_code == 200
        assert (sdir / "videos" / "prosaccade.mp4").exists()
        assert probe_mp4(sdir / "videos" / "prosaccade.mp4")["valid"] is True

        # Incomplete task uploaded as WebM -> still saved & converted to valid MP4, never discarded!
        r_up2 = client.post(
            f"/api/sessions/{pid}/{sid}/videos/antisaccade",
            files={"video": ("antisaccade.webm", webm_bytes, "video/webm")},
            data={
                "metadata_json": json.dumps(
                    {
                        "mime_type": "video/webm",
                        "recording_start_monotonic_ms": 2000.0,
                        "recording_end_monotonic_ms": 2800.0,
                        "duration_ms": 800.0,
                        "reported_fps": 15,
                        "measured_fps": 15.0,
                        "total_frames_logged": 12,
                        "is_incomplete_recording": True,
                    }
                )
            },
        )
        assert r_up2.status_code == 200
        assert r_up2.json()["recording"]["is_incomplete_recording"] is True
        assert r_up2.json()["recording"]["mp4_probe"]["transcoded_to_mp4"] is True
        assert probe_mp4(sdir / "videos" / "antisaccade.mp4")["valid"] is True

        # Mark session incomplete and verify metadata preservation
        r_patch = client.patch(
            f"/api/sessions/{pid}/{sid}",
            json={"status": "incomplete", "completed_tasks": ["prosaccade"], "incomplete_reason": "Simulated abort"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["status"] == "incomplete"

        # Verify CSV files have exact required headers and rows
        with (sdir / "task_logs" / "stimulus_events.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert rows[0]["participant_id"] == pid
        assert rows[0]["task_id"] == "prosaccade"


def test_all_frontend_js_modules_have_valid_syntax():
    js_files = sorted((PROJECT_ROOT / "static" / "js").rglob("*.js"))
    assert len(js_files) >= 12
    for jf in js_files:
        proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"JS syntax error in {jf}: {proc.stderr}"


def test_all_seven_expected_video_filenames_defined():
    expected = {
        "prosaccade.mp4",
        "antisaccade.mp4",
        "memory_guided_saccade.mp4",
        "change_detection.mp4",
        "stroop.mp4",
        "rapid_naming.mp4",
        "emotion_naming.mp4",
    }
    actual = {TASK_VIDEO_FILENAMES[t] for t in TASK_ORDER}
    assert actual == expected
