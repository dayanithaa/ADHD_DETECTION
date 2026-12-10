"""Paper-aligned task configurations and documented source-paper notes for Phase 1.

All values verified from:
- Paper 1: Yoo et al. (2024), Frontiers in Psychiatry 15:1337595
- Paper 2: Azevedo et al. (2026), JMIR Pediatrics and Parenting

Any parameter not explicitly enumerated in the source papers is clearly marked in
`documented_ambiguities` and exposed as editable configuration so nothing is silently invented.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STIMULI_DIR = PROJECT_ROOT / "stimuli"
STATIC_DIR = PROJECT_ROOT / "static"

TASK_ORDER: list[str] = [
    "prosaccade",
    "antisaccade",
    "memory_guided_saccade",
    "change_detection",
    "stroop",
    "rapid_naming",
    "emotion_naming",
]

TASK_VIDEO_FILENAMES: dict[str, str] = {
    "calibration": "calibration.mp4",
    "prosaccade": "prosaccade.mp4",
    "antisaccade": "antisaccade.mp4",
    "memory_guided_saccade": "memory_guided_saccade.mp4",
    "change_detection": "change_detection.mp4",
    "stroop": "stroop.mp4",
    "rapid_naming": "rapid_naming.mp4",
    "emotion_naming": "emotion_naming.mp4",
}

DEFAULT_TASK_CONFIGURATION: dict[str, Any] = {
    "schema_version": "1.0.0",
    "phase": "PHASE_1_RECORDING_ONLY",
    "camera": {
        "preferred_width": 1280,
        "preferred_height": 720,
        "preferred_fps": 30,
        "video_bits_per_second": 4_000_000,
        "preserve_full_frame": True,
        "allow_virtual_test_camera": False,
    },
    "calibration": {
        "enabled": True,
        "grid_type": "5-point",
        "target_duration_ms": 2000,
        "transition_delay_ms": 300,
        "points": {
            "5-point": [
                {"point_id": "C", "norm_x": 0.50, "norm_y": 0.50},
                {"point_id": "TL", "norm_x": 0.15, "norm_y": 0.15},
                {"point_id": "TR", "norm_x": 0.85, "norm_y": 0.15},
                {"point_id": "BL", "norm_x": 0.15, "norm_y": 0.85},
                {"point_id": "BR", "norm_x": 0.85, "norm_y": 0.85},
            ],
            "9-point": [
                {"point_id": "TL", "norm_x": 0.12, "norm_y": 0.12},
                {"point_id": "TC", "norm_x": 0.50, "norm_y": 0.12},
                {"point_id": "TR", "norm_x": 0.88, "norm_y": 0.12},
                {"point_id": "ML", "norm_x": 0.12, "norm_y": 0.50},
                {"point_id": "MC", "norm_x": 0.50, "norm_y": 0.50},
                {"point_id": "MR", "norm_x": 0.88, "norm_y": 0.50},
                {"point_id": "BL", "norm_x": 0.12, "norm_y": 0.88},
                {"point_id": "BC", "norm_x": 0.50, "norm_y": 0.88},
                {"point_id": "BR", "norm_x": 0.88, "norm_y": 0.88},
            ],
        },
        "source_note": "Pre-task calibration recording preserving target positions & video for Phase 2 (no gaze math in Phase 1).",
    },
    "tasks": {
        "prosaccade": {
            "task_id": "prosaccade",
            "display_name": "Task 1: Pro-Saccade Task",
            "reference": "Yoo et al. (2024), Frontiers in Psychiatry 15:1337595 (Fig. 1, Supp. Fig. 1)",
            "video_filename": "prosaccade.mp4",
            "trial_count": 30,
            "practice_trials": 4,
            "fixation_duration_ms": 1000,
            "gap_duration_ms": 200,
            "overlap_duration_ms": 1000,
            "target_duration_ms": 1000,
            "inter_trial_interval_ms": 1000,
            "paradigm_mode": "mixed_gap_overlap",
            "gap_trials": 15,
            "overlap_trials": 15,
            "target_eccentricity_norm": 0.35,
            "animal_stimuli": ["bear", "cat", "dog", "fox", "rabbit", "panda"],
            "randomize_locations": True,
            "documented_ambiguities": [
                "Exact gap vs. overlap split within the 30 stimuli, practice count, ITI, and exact visual angle/pixel eccentricity are depicted in Supplementary Fig. 1 rather than printed numerically in main text; all are exposed as editable config."
            ],
        },
        "antisaccade": {
            "task_id": "antisaccade",
            "display_name": "Task 2: Anti-Saccade Task",
            "reference": "Yoo et al. (2024), Frontiers in Psychiatry 15:1337595 (Fig. 1, Supp. Fig. 2)",
            "video_filename": "antisaccade.mp4",
            "trial_count": 48,
            "practice_trials": 4,
            "inter_trial_interval_ms": 5000,
            "fixation_duration_ms": 1000,
            "gap_duration_ms": 200,
            "overlap_duration_ms": 1000,
            "target_duration_ms": 1000,
            "paradigm_mode": "mixed_gap_overlap",
            "gap_trials": 24,
            "overlap_trials": 24,
            "target_eccentricity_norm": 0.35,
            "animal_stimuli": ["bear", "cat", "dog", "fox", "rabbit", "panda"],
            "randomize_locations": True,
            "show_correct_answer_during_trial": False,
            "documented_ambiguities": [
                "Paper reports 48 trials spaced 5 seconds apart mirroring the pro-saccade structure; exact gap/overlap split and practice count are configurable."
            ],
        },
        "memory_guided_saccade": {
            "task_id": "memory_guided_saccade",
            "display_name": "Task 3: Memory-Guided Saccade Task",
            "reference": "Yoo et al. (2024), Frontiers in Psychiatry 15:1337595 (Fig. 1, Supp. Fig. 3)",
            "video_filename": "memory_guided_saccade.mp4",
            "trial_count": 36,
            "practice_trials": 4,
            "initial_fixation_ms": 1000,
            "target_flash_ms": 500,
            "memory_delay_ms": 1000,
            "response_period_ms": 1500,
            "inter_trial_interval_ms": 1000,
            "target_locations": [
                {"id": "left_far", "norm_x": 0.14, "norm_y": 0.50},
                {"id": "left_near", "norm_x": 0.30, "norm_y": 0.50},
                {"id": "right_near", "norm_x": 0.70, "norm_y": 0.50},
                {"id": "right_far", "norm_x": 0.86, "norm_y": 0.50},
            ],
            "randomize_locations": True,
            "documented_ambiguities": [
                "Paper specifies 36 trials, 1000 ms initial FP, 500 ms peripheral target, and 1000 ms additional FP delay before FP offset; exact post-FP-offset response window and target coordinate set are editable."
            ],
        },
        "change_detection": {
            "task_id": "change_detection",
            "display_name": "Task 4: Change Detection Task",
            "reference": "Yoo et al. (2024), Frontiers in Psychiatry 15:1337595 (Fig. 1, Supp. Fig. 4)",
            "video_filename": "change_detection.mp4",
            "trial_count": 15,
            "practice_trials": 2,
            "image1_duration_ms": 240,
            "blank_duration_ms": 80,
            "image2_duration_ms": 240,
            "incorrect_timeout_ms": 20000,
            "show_selection_circle": True,
            "inter_trial_interval_ms": 800,
            "hit_radius_norm": 0.085,
            "progression_rule": "immediate_advance_on_correct_else_advance_after_20s_timeout",
            "stimulus_set": "bundled_documented_v1",
            "documented_ambiguities": [
                "Progression rule verified verbatim from Yoo et al. (2024): touching/clicking shows a selection circle; correct response advances immediately; incorrect/unfound advances after 20 s timeout.",
                "Original proprietary scene photographs are not published; 15 documented multi-object scenes (5 colour, 5 location, 5 presence/absence across center/periphery) are bundled and replaceable via stimuli/change_detection/manifest.json."
            ],
        },
        "stroop": {
            "task_id": "stroop",
            "display_name": "Task 5: Stroop Task",
            "reference": "Yoo et al. (2024), Frontiers in Psychiatry 15:1337595 (Fig. 1, Supp. Fig. 5)",
            "video_filename": "stroop.mp4",
            "preset": "100_trials_50c_50i",
            "total_trials": 100,
            "congruent_trials": 50,
            "incongruent_trials": 50,
            "practice_trials": 4,
            "max_stimulus_duration_ms": 5000,
            "fixation_interval_ms": 2000,
            "colors": ["red", "blue", "green", "yellow"],
            "font_family": "'Malgun Gothic', 'Segoe UI', sans-serif",
            "available_presets": {
                "100_trials_50c_50i": {"total_trials": 100, "congruent_trials": 50, "incongruent_trials": 50},
                "40_trials_20c_20i": {"total_trials": 40, "congruent_trials": 20, "incongruent_trials": 20},
            },
            "paper_discrepancy_warning": (
                "Yoo et al. (2024) main text states 'a total of 40 trials, including 50 congruent and 50 incongruent trials' "
                "(40 vs. 50+50=100). Trial counts remain editable in UI and task_configuration.json until resolved."
            ),
            "documented_ambiguities": [
                "Paper discrepancy between reported total (40) and congruent+incongruent sum (50+50=100); both presets and custom counts are editable.",
                "Original study presented Korean color words in Malgun Gothic size 144 black text inside a colored rectangle; English color labels (RED, BLUE, GREEN, YELLOW) are rendered in black text inside colored rectangles."
            ],
        },
        "rapid_naming": {
            "task_id": "rapid_naming",
            "display_name": "Task 6: Rapid Naming of Shapes and Colours",
            "reference": "Azevedo et al. (2026), JMIR Pediatrics and Parenting; CNAB Rapid Naming of Shapes & Colours",
            "video_filename": "rapid_naming.mp4",
            "rows": 5,
            "cols": 10,
            "total_items": 50,
            "shapes": ["triangle", "circle", "square"],
            "colors": ["yellow", "green", "blue"],
            "practice_enabled": True,
            "practice_items": 5,
            "fixed_grid_seed": 20260810,
            "documented_ambiguities": [
                "CNAB Rapid Naming of Shapes and Colours (ages 7-15) uses 5 rows x 10 elements = 50 items of triangles, circles, and squares in yellow, green, and blue. Exact copyrighted sheet sequence is not printed verbatim; a fixed, deterministic, documented 5x10 balanced layout is stored and editable."
            ],
        },
        "emotion_naming": {
            "task_id": "emotion_naming",
            "display_name": "Task 7: Emotion Naming Task",
            "reference": "Azevedo et al. (2026), JMIR Pediatrics and Parenting",
            "video_filename": "emotion_naming.mp4",
            "emotions": ["happiness", "sadness", "anger", "fear", "surprise"],
            "faces_per_trial": 4,
            "trial_count": 10,
            "practice_trials": 2,
            "inter_trial_interval_ms": 1000,
            "max_trial_duration_ms": None,
            "stimulus_set": "bundled_documented_v1",
            "separate_stimulus_and_participant_expression": True,
            "documented_ambiguities": [
                "Paper specifies 4 simultaneously displayed distinct facial expressions per trial drawn from 5 basic Ekman emotions (happiness, sadness, anger, fear, surprise), but does not publish exact trial count, exposure timeout, or raw face photographs.",
                "Default uses a fixed, documented 10-trial balanced manifest (2 trials per target emotion) with bundled standardized expression cards, and automatically loads custom licensed face photos if placed in stimuli/emotion_naming/manifest.json.",
                "Stimulus emotions (stimulus_emotion) are strictly separated from participant facial expressions (to be extracted later in Phase 2 via EmoNet)."
            ],
        },
    },
}


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge overrides into a deep copy of base."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_effective_task_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return effective task configuration with optional session-level overrides applied."""
    if not overrides:
        return copy.deepcopy(DEFAULT_TASK_CONFIGURATION)
    return deep_merge(DEFAULT_TASK_CONFIGURATION, overrides)
