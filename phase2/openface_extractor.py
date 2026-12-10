"""Step 3: OpenFace 2.x CLI runner and standard CSV ingestor.

Supports:
1. Invoking an installed OpenFace `FeatureExtraction` executable (`--openface-bin` or `OPENFACE_BIN`).
2. Ingesting existing OpenFace 2.x output CSVs (`data/<pid>/<sid>/openface/<task_id>.csv`)
   conforming to https://github.com/TadasBaltrusaitis/OpenFace/wiki/Output-Format.

Invalid frames (`success == 0` or `confidence < min_confidence`) are explicitly
preserved as invalid observations (`of_gaze_valid = False`, gaze fields = NaN).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OPENFACE_GAZE_COLUMNS = [
    "gaze_0_x",
    "gaze_0_y",
    "gaze_0_z",
    "gaze_1_x",
    "gaze_1_y",
    "gaze_1_z",
    "gaze_angle_x",
    "gaze_angle_y",
]

OPENFACE_POSE_COLUMNS = [
    "pose_Tx",
    "pose_Ty",
    "pose_Tz",
    "pose_Rx",
    "pose_Ry",
    "pose_Rz",
]


def resolve_openface_binary(explicit_path: str | None = None) -> Path | None:
    """Locate OpenFace FeatureExtraction binary from explicit path, env var, tools/openface, or PATH."""
    from phase2.config import PROJECT_ROOT

    local_default = PROJECT_ROOT / "tools" / "openface" / "FeatureExtraction.exe"
    candidates = [
        explicit_path,
        os.environ.get("OPENFACE_BIN"),
        str(local_default) if local_default.exists() else None,
        shutil.which("FeatureExtraction.exe"),
        shutil.which("FeatureExtraction"),
    ]
    for cand in candidates:
        if cand:
            p = Path(cand)
            if p.exists() and p.is_file():
                return p
    return None


class OpenFaceExtractor:
    """Runs OpenFace 2.x CLI or ingests pre-exported OpenFace CSVs."""

    def __init__(self, openface_bin: str | None = None, min_confidence: float = 0.70) -> None:
        self.binary_path = resolve_openface_binary(openface_bin)
        self.min_confidence = float(min_confidence)

    def run_cli_on_video(self, video_path: Path, out_dir: Path) -> Path | None:
        """Execute OpenFace FeatureExtraction on a single video and return generated CSV path."""
        if self.binary_path is None:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.binary_path.resolve()),
            "-f",
            str(video_path.resolve()),
            "-out_dir",
            str(out_dir.resolve()),
            "-2Dfp",
            "-3Dfp",
            "-pose",
            "-aus",
            "-gaze",
        ]
        # Run from OpenFace binary directory so relative model/ and classifiers/ paths resolve reliably
        proc = subprocess.run(
            cmd,
            cwd=str(self.binary_path.resolve().parent),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        csv_path = out_dir / f"{video_path.stem}.csv"
        if proc.returncode == 0 and csv_path.exists() and csv_path.stat().st_size > 0:
            return csv_path
        raise RuntimeError(
            f"OpenFace CLI failed for {video_path.name} (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-500:]}"
        )

    def parse_openface_csv(self, csv_path: Path, expected_n_frames: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Parse OpenFace 2.x CSV into standardized per-frame dictionaries."""
        df = pd.read_csv(csv_path)
        # OpenFace CSV headers often contain leading whitespace after commas
        df.columns = [c.strip() for c in df.columns]

        # If multiple faces appear per frame, keep face_id == 0 (primary participant) or highest confidence
        if "frame" in df.columns and df["frame"].duplicated().any():
            if "confidence" in df.columns:
                df = df.sort_values(["frame", "confidence"], ascending=[True, False]).drop_duplicates("frame")
            else:
                df = df.drop_duplicates("frame")

        # Map 1-based OpenFace `frame` column -> 0-based video frame index
        frame_lookup: dict[int, pd.Series] = {}
        if "frame" in df.columns:
            for _, r in df.iterrows():
                frame_lookup[int(r["frame"]) - 1] = r
        else:
            for idx, r in df.iterrows():
                frame_lookup[int(idx)] = r

        au_cols = [c for c in df.columns if c.startswith("AU") and (c.endswith("_r") or c.endswith("_c"))]
        has_binocular = all(c in df.columns for c in ("gaze_0_x", "gaze_0_y", "gaze_0_z", "gaze_1_x", "gaze_1_y", "gaze_1_z"))

        rows: list[dict[str, Any]] = []
        valid_count = 0
        for i in range(expected_n_frames):
            src = frame_lookup.get(i)
            row = self._empty_row()
            if src is None:
                rows.append(row)
                continue

            conf = float(src.get("confidence", np.nan)) if pd.notna(src.get("confidence")) else np.nan
            success = int(src.get("success", 0)) if pd.notna(src.get("success")) else 0
            of_ts = float(src.get("timestamp", np.nan)) if pd.notna(src.get("timestamp")) else np.nan

            row["of_confidence"] = round(conf, 4) if not np.isnan(conf) else np.nan
            row["of_success"] = success
            row["of_timestamp_sec"] = round(of_ts, 4) if not np.isnan(of_ts) else np.nan

            gaze_valid = bool(
                success == 1
                and not np.isnan(conf)
                and conf >= self.min_confidence
                and pd.notna(src.get("gaze_angle_x"))
                and pd.notna(src.get("gaze_angle_y"))
            )
            row["of_gaze_valid"] = gaze_valid

            if gaze_valid:
                valid_count += 1
                for col in OPENFACE_GAZE_COLUMNS + OPENFACE_POSE_COLUMNS:
                    if col in src and pd.notna(src[col]):
                        row[f"of_{col}"] = round(float(src[col]), 6)

                # Compute unit average gaze vector from eye 0 and eye 1 when binocular vectors exist
                if has_binocular:
                    v0 = np.array([float(src["gaze_0_x"]), float(src["gaze_0_y"]), float(src["gaze_0_z"])], dtype=float)
                    v1 = np.array([float(src["gaze_1_x"]), float(src["gaze_1_y"]), float(src["gaze_1_z"])], dtype=float)
                    if np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)):
                        avg = 0.5 * (v0 + v1)
                        norm = float(np.linalg.norm(avg))
                        if norm > 1e-8:
                            u = avg / norm
                            row["of_gaze_unit_x"] = round(float(u[0]), 6)
                            row["of_gaze_unit_y"] = round(float(u[1]), 6)
                            row["of_gaze_unit_z"] = round(float(u[2]), 6)

                for au_col in au_cols[:20]:
                    if pd.notna(src[au_col]):
                        row[f"of_{au_col}"] = round(float(src[au_col]), 4)

            rows.append(row)

        meta = {
            "openface_available": True,
            "source_csv": str(csv_path),
            "has_binocular_vectors": has_binocular,
            "au_columns_found": len(au_cols),
            "valid_frames": valid_count,
            "total_frames": expected_n_frames,
        }
        return rows, meta

    def extract_for_task(
        self,
        video_path: Path | None,
        existing_csv_path: Path | None,
        work_out_dir: Path,
        expected_n_frames: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Use pre-exported OpenFace CSV if present, else run CLI if configured, else mark unavailable."""
        if existing_csv_path is not None and existing_csv_path.exists():
            return self.parse_openface_csv(existing_csv_path, expected_n_frames)

        if self.binary_path is not None and video_path is not None and video_path.exists():
            generated_csv = self.run_cli_on_video(video_path, work_out_dir)
            if generated_csv is not None:
                return self.parse_openface_csv(generated_csv, expected_n_frames)

        # OpenFace not available -> preserve all frames explicitly as invalid gaze (never fabricated)
        rows = [self._empty_row() for _ in range(expected_n_frames)]
        meta = {
            "openface_available": False,
            "source_csv": None,
            "has_binocular_vectors": False,
            "au_columns_found": 0,
            "valid_frames": 0,
            "total_frames": expected_n_frames,
            "unavailable_reason": (
                "OpenFace FeatureExtraction binary is not configured (set OPENFACE_BIN or --openface-bin) "
                "and no pre-exported OpenFace CSV was found under session/openface/."
            ),
        }
        return rows, meta

    @staticmethod
    def _empty_row() -> dict[str, Any]:
        row: dict[str, Any] = {
            "of_gaze_valid": False,
            "of_confidence": np.nan,
            "of_success": 0,
            "of_timestamp_sec": np.nan,
            "of_gaze_unit_x": np.nan,
            "of_gaze_unit_y": np.nan,
            "of_gaze_unit_z": np.nan,
        }
        for col in OPENFACE_GAZE_COLUMNS + OPENFACE_POSE_COLUMNS:
            row[f"of_{col}"] = np.nan
        return row
