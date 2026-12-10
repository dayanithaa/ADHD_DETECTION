"""CLI entrypoint to run the Phase 2 Feature Extraction Pipeline on a Phase 1 participant session."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phase2.config import DATA_DIR, Phase2Config
from phase2.feature_extraction_pipeline import run_phase2_pipeline
from phase2.session_loader import find_latest_session


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Eye-Tracking & Facial Emotion Feature Extraction")
    parser.add_argument("--participant", required=True, help="Participant ID under data/ (e.g. TEST_P001)")
    parser.add_argument("--session", default=None, help="Specific Session ID (defaults to latest)")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Base data directory (default: data/)")
    parser.add_argument("--openface-bin", default=None, help="Path to OpenFace FeatureExtraction.exe")
    parser.add_argument("--yoo-spatial-px", type=float, default=65.0, help="Yoo-inspired spatial threshold (px)")
    parser.add_argument("--azevedo-ivt-deg-s", type=float, default=30.0, help="Azevedo I-VT velocity threshold (deg/s)")
    parser.add_argument("--device", default="cpu", help="PyTorch device for EmoNet (cpu or cuda)")
    args = parser.parse_args()

    session_dir = find_latest_session(Path(args.data_dir), args.participant, args.session)
    cfg = Phase2Config(
        openface_bin=args.openface_bin,
        yoo_spatial_threshold_px=args.yoo_spatial_px,
        azevedo_ivt_velocity_threshold_deg_s=args.azevedo_ivt_deg_s,
        emonet_device=args.device,
    )

    summary = run_phase2_pipeline(session_dir=session_dir, cfg=cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
