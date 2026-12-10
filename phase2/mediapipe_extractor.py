"""Step 2: MediaPipe Face Landmarker extractor (Tasks API).

Extracts face landmarks, eye-region geometry (EAR), iris-related landmarks,
head-pose rotation from facial transformation matrix, blendshapes, and tracking validity.

STRICT RESEARCH CONSTRAINT:
MediaPipe iris landmarks alone are NOT calibrated screen gaze and are NEVER used
to compute screen-based fixations, saccades, or AOI metrics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

# MediaPipe 478-landmark indices (FaceLandmarker)
_LEFT_EYE_EAR_IDX = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_EAR_IDX = (362, 385, 387, 263, 373, 380)
_LEFT_IRIS_CENTER = 468
_RIGHT_IRIS_CENTER = 473

_KEY_BLENDSHAPES = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeLookDownLeft",
    "eyeLookInRight",
    "eyeLookOutRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "jawOpen",
)


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _compute_ear(landmarks: Any, idxs: tuple[int, int, int, int, int, int], w: int, h: int) -> float:
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in idxs]
    v1 = _dist2d(pts[1], pts[5])
    v2 = _dist2d(pts[2], pts[4])
    horiz = _dist2d(pts[0], pts[3])
    if horiz <= 1e-6:
        return float("nan")
    return round((v1 + v2) / (2.0 * horiz), 5)


def _rotation_matrix_to_euler_deg(mat4: np.ndarray) -> tuple[float, float, float]:
    """Convert 4x4 facial transformation matrix to (pitch, yaw, roll) in degrees."""
    r = mat4[:3, :3]
    sy = math.sqrt(float(r[0, 0] ** 2 + r[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(-r[2, 0]), sy)
        roll = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        pitch = math.atan2(float(-r[1, 2]), float(r[1, 1]))
        yaw = math.atan2(float(-r[2, 0]), sy)
        roll = 0.0
    return (
        round(math.degrees(pitch), 3),
        round(math.degrees(yaw), 3),
        round(math.degrees(roll), 3),
    )


class MediaPipeFaceExtractor:
    """Wrapper around MediaPipe Tasks FaceLandmarker for per-frame facial geometry & QC."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.available = False
        self.unavailable_reason = ""
        self._mp = None
        self._vision = None

        if not self.model_path.exists():
            self.unavailable_reason = f"MediaPipe model file not found: {self.model_path}"
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            self._mp = mp
            self._mp_python = mp_python
            self._vision = mp_vision
            self.available = True
        except Exception as exc:
            self.unavailable_reason = f"MediaPipe import failed: {exc}"

    def _create_landmarker(self, running_mode: str = "IMAGE"):
        base_opts = self._mp_python.BaseOptions(model_asset_path=str(self.model_path))
        mode = (
            self._vision.RunningMode.VIDEO
            if running_mode == "VIDEO"
            else self._vision.RunningMode.IMAGE
        )
        opts = self._vision.FaceLandmarkerOptions(
            base_options=base_opts,
            running_mode=mode,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return self._vision.FaceLandmarker.create_from_options(opts)

    def extract_from_rgb_frame(self, landmarker: Any, rgb_frame: np.ndarray, timestamp_ms: int | None = None) -> dict[str, Any]:
        """Run MediaPipe FaceLandmarker on a single RGB uint8 frame."""
        h, w = rgb_frame.shape[:2]
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        if timestamp_ms is not None:
            result = landmarker.detect_for_video(mp_img, int(timestamp_ms))
        else:
            result = landmarker.detect(mp_img)

        base_row: dict[str, Any] = {
            "mp_face_valid": False,
            "mp_landmark_count": 0,
            "mp_bbox_x": np.nan,
            "mp_bbox_y": np.nan,
            "mp_bbox_w": np.nan,
            "mp_bbox_h": np.nan,
            "mp_left_ear": np.nan,
            "mp_right_ear": np.nan,
            "mp_mean_ear": np.nan,
            "mp_left_iris_norm_x": np.nan,
            "mp_left_iris_norm_y": np.nan,
            "mp_right_iris_norm_x": np.nan,
            "mp_right_iris_norm_y": np.nan,
            "mp_head_pitch_deg": np.nan,
            "mp_head_yaw_deg": np.nan,
            "mp_head_roll_deg": np.nan,
            "mp_blink_likely": False,
        }
        for bs_name in _KEY_BLENDSHAPES:
            base_row[f"mp_bs_{bs_name}"] = np.nan

        if not result.face_landmarks:
            return base_row

        lms = result.face_landmarks[0]
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        x_min, x_max = max(0.0, min(xs)), min(float(w), max(xs))
        y_min, y_max = max(0.0, min(ys)), min(float(h), max(ys))

        left_ear = _compute_ear(lms, _LEFT_EYE_EAR_IDX, w, h)
        right_ear = _compute_ear(lms, _RIGHT_EYE_EAR_IDX, w, h)
        mean_ear = float(np.nanmean([left_ear, right_ear])) if not (math.isnan(left_ear) and math.isnan(right_ear)) else float("nan")

        base_row.update(
            {
                "mp_face_valid": True,
                "mp_landmark_count": len(lms),
                "mp_bbox_x": round(x_min, 2),
                "mp_bbox_y": round(y_min, 2),
                "mp_bbox_w": round(x_max - x_min, 2),
                "mp_bbox_h": round(y_max - y_min, 2),
                "mp_left_ear": left_ear,
                "mp_right_ear": right_ear,
                "mp_mean_ear": round(mean_ear, 5) if not math.isnan(mean_ear) else np.nan,
            }
        )

        # Iris landmarks (indices 468 & 473 when 478 landmarks present) — geometry only, NOT screen gaze
        if len(lms) > _RIGHT_IRIS_CENTER:
            base_row["mp_left_iris_norm_x"] = round(float(lms[_LEFT_IRIS_CENTER].x), 6)
            base_row["mp_left_iris_norm_y"] = round(float(lms[_LEFT_IRIS_CENTER].y), 6)
            base_row["mp_right_iris_norm_x"] = round(float(lms[_RIGHT_IRIS_CENTER].x), 6)
            base_row["mp_right_iris_norm_y"] = round(float(lms[_RIGHT_IRIS_CENTER].y), 6)

        # Facial transformation matrix -> Euler angles
        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
            if mat.shape == (4, 4):
                pitch, yaw, roll = _rotation_matrix_to_euler_deg(mat)
                base_row["mp_head_pitch_deg"] = pitch
                base_row["mp_head_yaw_deg"] = yaw
                base_row["mp_head_roll_deg"] = roll

        # Blendshapes
        blink_left = 0.0
        blink_right = 0.0
        if result.face_blendshapes:
            bs_map = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}
            for bs_name in _KEY_BLENDSHAPES:
                if bs_name in bs_map:
                    base_row[f"mp_bs_{bs_name}"] = round(bs_map[bs_name], 5)
            blink_left = bs_map.get("eyeBlinkLeft", 0.0)
            blink_right = bs_map.get("eyeBlinkRight", 0.0)

        # Blink flag from blendshape or EAR geometry
        base_row["mp_blink_likely"] = bool(
            (blink_left > 0.55 and blink_right > 0.55)
            or (not math.isnan(mean_ear) and mean_ear < 0.16)
        )
        return base_row

    def process_video_frames(self, rgb_frames: list[np.ndarray], timestamps_ms: np.ndarray) -> list[dict[str, Any]]:
        """Process a sequence of RGB frames from one video using FaceLandmarker VIDEO mode."""
        if not self.available:
            return [
                {
                    "mp_face_valid": False,
                    "mp_landmark_count": 0,
                    "mp_bbox_x": np.nan,
                    "mp_bbox_y": np.nan,
                    "mp_bbox_w": np.nan,
                    "mp_bbox_h": np.nan,
                    "mp_left_ear": np.nan,
                    "mp_right_ear": np.nan,
                    "mp_mean_ear": np.nan,
                    "mp_left_iris_norm_x": np.nan,
                    "mp_left_iris_norm_y": np.nan,
                    "mp_right_iris_norm_x": np.nan,
                    "mp_right_iris_norm_y": np.nan,
                    "mp_head_pitch_deg": np.nan,
                    "mp_head_yaw_deg": np.nan,
                    "mp_head_roll_deg": np.nan,
                    "mp_blink_likely": False,
                }
                for _ in rgb_frames
            ]

        rows: list[dict[str, Any]] = []
        with self._create_landmarker(running_mode="VIDEO") as landmarker:
            prev_ts = -1
            for i, frame in enumerate(rgb_frames):
                raw_ts = int(round(float(timestamps_ms[i]))) if i < len(timestamps_ms) else i * 33
                # MediaPipe VIDEO mode requires strictly increasing integer millisecond timestamps
                ts_int = raw_ts if raw_ts > prev_ts else prev_ts + 1
                prev_ts = ts_int
                rows.append(self.extract_from_rgb_frame(landmarker, frame, timestamp_ms=ts_int))
        return rows
