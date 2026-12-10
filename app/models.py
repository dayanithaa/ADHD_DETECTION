"""Pydantic data models for Phase 1 recording sessions, logs, and metadata."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


TaskId = Literal[
    "calibration",
    "prosaccade",
    "antisaccade",
    "memory_guided_saccade",
    "change_detection",
    "stroop",
    "rapid_naming",
    "emotion_naming",
]


class SessionCreateRequest(BaseModel):
    participant_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    experimenter_notes: str = ""
    screen_width: int = Field(default=1920, ge=320)
    screen_height: int = Field(default=1080, ge=240)
    device_pixel_ratio: float = Field(default=1.0, gt=0)
    browser_user_agent: str = ""
    client_time_origin_epoch_ms: float = Field(..., description="Browser performance.timeOrigin (epoch ms)")
    client_monotonic_now_ms: float = Field(..., description="Browser performance.now() at session create")
    task_config_overrides: dict[str, Any] = Field(default_factory=dict)
    camera_checklist: dict[str, Any] = Field(default_factory=dict)


class SessionUpdateRequest(BaseModel):
    status: Optional[Literal["active", "paused", "completed", "incomplete", "aborted"]] = None
    completed_tasks: Optional[list[str]] = None
    incomplete_reason: Optional[str] = None
    experimenter_notes: Optional[str] = None
    camera_checklist: Optional[dict[str, Any]] = None


class ClockSyncRequest(BaseModel):
    client_send_monotonic_ms: float
    client_time_origin_epoch_ms: float


class StimulusEventRecord(BaseModel):
    task_id: TaskId
    trial_id: str
    is_practice: bool = False
    event_type: str
    stimulus_id: str = ""
    stimulus_onset_ms: Optional[float] = None
    stimulus_offset_ms: Optional[float] = None
    frame_timestamp_ms: Optional[float] = None
    utc_timestamp: str = ""
    stimulus_x: Optional[float] = None
    stimulus_y: Optional[float] = None
    stimulus_w: Optional[float] = None
    stimulus_h: Optional[float] = None
    screen_w: Optional[int] = None
    screen_h: Optional[int] = None
    target_location: str = ""
    correct_response: str = ""
    participant_response: str = ""
    response_timestamp_ms: Optional[float] = None
    trial_completion_status: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResponseEventRecord(BaseModel):
    task_id: TaskId
    trial_id: str
    is_practice: bool = False
    stimulus_id: str = ""
    target_location: str = ""
    correct_response: str = ""
    participant_response: str = ""
    is_correct: Optional[bool] = None
    stimulus_onset_ms: Optional[float] = None
    response_timestamp_ms: float
    response_latency_ms: Optional[float] = None
    frame_timestamp_ms: Optional[float] = None
    utc_timestamp: str = ""
    click_x: Optional[float] = None
    click_y: Optional[float] = None
    trial_completion_status: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrialMetadataRecord(BaseModel):
    task_id: TaskId
    trial_id: str
    trial_index: int
    is_practice: bool = False
    stimulus_id: str = ""
    condition: str = ""
    target_location: str = ""
    trial_onset_ms: Optional[float] = None
    trial_offset_ms: Optional[float] = None
    stimulus_onset_ms: Optional[float] = None
    stimulus_offset_ms: Optional[float] = None
    fixation_onset_ms: Optional[float] = None
    fixation_offset_ms: Optional[float] = None
    correct_response: str = ""
    participant_response: str = ""
    response_timestamp_ms: Optional[float] = None
    response_latency_ms: Optional[float] = None
    trial_completion_status: str = "completed"
    metadata: dict[str, Any] = Field(default_factory=dict)


class FrameTimestampRecord(BaseModel):
    task_id: TaskId
    video_filename: str
    frame_index: int
    frame_timestamp_ms: float
    media_time_ms: Optional[float] = None
    expected_display_time_ms: Optional[float] = None
    presented_frames: Optional[int] = None
    estimated_dropped_frames: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None


class LogBatchRequest(BaseModel):
    stimulus_events: list[StimulusEventRecord] = Field(default_factory=list)
    response_events: list[ResponseEventRecord] = Field(default_factory=list)
    trial_metadata: list[TrialMetadataRecord] = Field(default_factory=list)
    frame_timestamps: list[FrameTimestampRecord] = Field(default_factory=list)


class CalibrationTargetRecord(BaseModel):
    point_index: int
    point_id: str
    norm_x: float
    norm_y: float
    screen_x: float
    screen_y: float
    onset_monotonic_ms: float
    offset_monotonic_ms: float
    frame_timestamp_ms: Optional[float] = None
    utc_onset: str = ""
    utc_offset: str = ""


class CalibrationMetadataRequest(BaseModel):
    grid_type: str = "5-point"
    screen_width: int
    screen_height: int
    device_pixel_ratio: float = 1.0
    calibration_start_ms: float
    calibration_end_ms: float
    video_filename: str = "calibration.mp4"
    completed: bool = True
    targets: list[CalibrationTargetRecord] = Field(default_factory=list)
    notes: str = ""
