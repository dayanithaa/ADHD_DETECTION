"""Explicit configuration, thresholds, and feature provenance registry for Phase 2.

Every parameter not disclosed verbatim by the source papers is explicitly flagged
as an implementation-specific setting and never falsely attributed to the authors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

MEDIAPIPE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
EMONET_DIR = MODELS_DIR / "emonet"
EMONET_CHECKPOINT_PATH = EMONET_DIR / "emonet_8.pth"

# Canonical 7 Phase 1 tasks
PHASE1_TASKS: list[str] = [
    "prosaccade",
    "antisaccade",
    "memory_guided_saccade",
    "change_detection",
    "stroop",
    "rapid_naming",
    "emotion_naming",
]

# Official Toisoul et al. (2021) face-analysis/emonet 8-class output mapping
# Raw model output `expression` is UNNORMALIZED LOGITS of length 8; apply softmax for probabilities.
EMONET_8_CLASSES: dict[int, str] = {
    0: "neutral",
    1: "happiness",
    2: "sadness",
    3: "surprise",
    4: "fear",
    5: "disgust",
    6: "anger",
    7: "contempt",
}

AZEVEDO_TARGET_EMOTIONS: list[str] = [
    "happiness",
    "sadness",
    "anger",
    "fear",
    "surprise",
]

# Explicit documented valence grouping for Azevedo et al. (2026) Negative-to-Positive Fixation Ratio.
# Surprise is valence-ambiguous in Ekman/AffectNet and is documented as excluded from the polarity ratio.
NEGATIVE_EMOTIONS: set[str] = {"sadness", "anger", "fear"}
POSITIVE_EMOTIONS: set[str] = {"happiness"}
AMBIGUOUS_VALENCE_EMOTIONS: set[str] = {"surprise"}

# Explicitly excluded under-specified metrics from Section 11.3 of the Research Brief
EXCLUDED_UNDERSPECIFIED_METRICS: list[dict[str, str]] = [
    {
        "feature_name": "emotion_intensity",
        "source_paper": "Azevedo et al. (2026)",
        "reason": "Under-specified in accessible methods; complete equation/normalization not disclosed.",
    },
    {
        "feature_name": "emotion_transition_rate",
        "source_paper": "Azevedo et al. (2026)",
        "reason": "Under-specified in accessible methods; transition definition, window, and denominator not disclosed.",
    },
    {
        "feature_name": "valence_balance",
        "source_paper": "Azevedo et al. (2026)",
        "reason": "Under-specified in accessible methods; formula and class-to-valence mapping not disclosed.",
    },
    {
        "feature_name": "composite_indices_AII_OCI_ERI_VEI_SEI",
        "source_paper": "Azevedo et al. (2026)",
        "reason": "Under-specified composite variables; component weights/equations not disclosed.",
    },
    {
        "feature_name": "gaze_emotion_congruence",
        "source_paper": "Azevedo et al. (2026)",
        "reason": "Under-specified composite index; excluded until original feature dictionary/code is available.",
    },
    {
        "feature_name": "yoo_exact_saccade_latency",
        "source_paper": "Yoo et al. (2024)",
        "reason": "Paper reports latency statistics but does not specify exact time origin; omitted from strict replication.",
    },
]

# Task-to-primary-feature mapping (Section 7 of Phase 2 specification)
TASK_FEATURE_MAP: dict[str, dict[str, Any]] = {
    "prosaccade": {
        "primary_paper": "Yoo et al. (2024)",
        "detectors": ["yoo_spatial_clustering"],
        "extract_yoo": True,
        "extract_wiebe": False,
        "extract_azevedo_gaze": False,
        "extract_aoi_emotion": False,
        "extract_emotion_duration": False,
    },
    "antisaccade": {
        "primary_paper": "Yoo et al. (2024)",
        "detectors": ["yoo_spatial_clustering"],
        "extract_yoo": True,
        "extract_wiebe": False,
        "extract_azevedo_gaze": False,
        "extract_aoi_emotion": False,
        "extract_emotion_duration": False,
    },
    "memory_guided_saccade": {
        "primary_paper": "Yoo et al. (2024)",
        "detectors": ["yoo_spatial_clustering"],
        "extract_yoo": True,
        "extract_wiebe": False,
        "extract_azevedo_gaze": False,
        "extract_aoi_emotion": False,
        "extract_emotion_duration": False,
    },
    "change_detection": {
        "primary_paper": "Yoo et al. (2024)",
        "detectors": ["yoo_spatial_clustering"],
        "extract_yoo": True,
        "extract_wiebe": False,
        "extract_azevedo_gaze": False,
        "extract_aoi_emotion": False,
        "extract_emotion_duration": False,
    },
    "stroop": {
        "primary_paper": "Yoo et al. (2024)",
        "detectors": ["yoo_spatial_clustering"],
        "extract_yoo": True,
        "extract_wiebe": False,
        "extract_azevedo_gaze": False,
        "extract_aoi_emotion": False,
        "extract_emotion_duration": False,
    },
    "rapid_naming": {
        "primary_paper": "Azevedo et al. (2026)",
        "detectors": ["azevedo_ivt"],
        "extract_yoo": False,
        "extract_wiebe": False,
        "extract_azevedo_gaze": True,
        "extract_aoi_emotion": False,
        "extract_emotion_duration": True,
    },
    "emotion_naming": {
        "primary_paper": "Azevedo et al. (2026)",
        "detectors": ["azevedo_ivt"],
        "extract_yoo": False,
        "extract_wiebe": False,
        "extract_azevedo_gaze": True,
        "extract_aoi_emotion": True,
        "extract_emotion_duration": True,
    },
}


@dataclass
class Phase2Config:
    """Explicitly documented configuration for all Phase 2 extractors and detectors."""

    # Model paths
    mediapipe_model_path: Path = MEDIAPIPE_MODEL_PATH
    emonet_checkpoint_path: Path = EMONET_CHECKPOINT_PATH
    openface_bin: str | None = None  # Path to OpenFace FeatureExtraction.exe or None

    # Quality & tracking validity thresholds (implementation-specific)
    openface_min_confidence: float = 0.70
    min_valid_observation_ratio: float = 0.50
    min_valid_observation_ms: float = 200.0
    max_frame_gap_ms: float = 120.0  # Gaps larger than this are NOT bridged (gaze path length & Δt)
    viewing_distance_cm: float = 60.0  # Assumed screen viewing distance for visual-angle conversion (documented)
    screen_width_cm: float = 34.4  # Typical 15.6" 16:9 display width (documented assumption if unknown)

    # Yoo et al. (2024) Spatial Clustering (Section 9.1)
    # Paper specifies >70 ms minimum fixation duration; spatial radius is NOT disclosed by Yoo et al.
    yoo_min_fixation_duration_ms: float = 70.0  # PAPER-DEFINED (>70 ms)
    yoo_spatial_threshold_px: float = 65.0  # IMPLEMENTATION-SPECIFIC (not disclosed by Yoo et al.)
    yoo_max_sample_gap_ms: float = 120.0  # IMPLEMENTATION-SPECIFIC gap breaker
    yoo_min_saccade_duration_ms: float = 15.0  # IMPLEMENTATION-SPECIFIC sanity floor

    # Wiebe et al. (2024) / Nyström–Holmqvist (2010) (Section 9.2 & [8])
    wiebe_min_sampling_hz_for_strict: float = 60.0  # Ordinary 30 fps webcam cannot replicate peak velocity
    wiebe_max_interp_gap_ms: float = 75.0  # Standard short-gap interpolation limit (documented)
    wiebe_savgol_window_ms: float = 20.0  # Second-order Savitzky-Golay smoothing window (~20 ms per NH2010)
    wiebe_savgol_polyorder: int = 2  # PAPER-DEFINED (second-order Savitzky-Golay)
    wiebe_nh_initial_peak_vel_deg_s: float = 200.0  # NH2010 initial peak velocity threshold
    wiebe_nh_peak_factor: float = 6.0  # NH2010 PT = median + 6 * std_robust
    wiebe_nh_onset_factor: float = 3.0  # NH2010 ST = median + 3 * std_robust
    wiebe_min_fixation_duration_ms: float = 40.0  # NH2010 default minimum fixation
    wiebe_min_saccade_duration_ms: float = 10.0  # NH2010 minimum saccade duration

    # Azevedo et al. (2026) I-VT Fixation Detection (Section 9.3)
    # Paper specifies >=100 ms minimum fixation duration; numeric velocity threshold is NOT disclosed.
    azevedo_min_fixation_duration_ms: float = 100.0  # PAPER-PARAMETER (>=100 ms)
    azevedo_ivt_velocity_threshold_deg_s: float = 30.0  # IMPLEMENTATION-SPECIFIC (not disclosed by Azevedo et al.)
    azevedo_ivt_velocity_threshold_px_s: float = 1200.0  # Fallback pixel/s threshold if deg unavailable
    azevedo_max_sample_gap_ms: float = 120.0

    # Calibration validation
    calibration_min_points: int = 4
    calibration_max_rmse_px: float = 180.0  # Flag calibration failed if error exceeds threshold

    # AOI assignment margin (pixels)
    aoi_margin_px: float = 10.0

    # EmoNet inference
    emonet_device: str = "cpu"
    emonet_batch_size: int = 16
    emonet_face_pad_ratio: float = 0.25
    run_emonet_all_tasks: bool = False  # Default: run EmoNet on tasks mapped to expression features (Tasks 6-7)

    def to_dict(self) -> dict[str, Any]:
        out = {}
        for k, v in self.__dict__.items():
            out[k] = str(v) if isinstance(v, Path) else v
        return out
