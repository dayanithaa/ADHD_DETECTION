"""Generate and verify all fixed, documented stimulus sets for Tasks 4, 6, and 7."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.stimuli_catalog import (
    build_rapid_naming_grid,
    ensure_change_detection_assets,
    ensure_emotion_naming_assets,
)


def main() -> None:
    cd = ensure_change_detection_assets()
    rn = build_rapid_naming_grid()
    em = ensure_emotion_naming_assets()

    print(
        json.dumps(
            {
                "change_detection": {
                    "source": cd["source"],
                    "practice_pairs": len(cd["practice_pairs"]),
                    "trial_pairs": len(cd["trial_pairs"]),
                },
                "rapid_naming": {
                    "source": rn["source"],
                    "rows": rn["rows"],
                    "cols": rn["cols"],
                    "total_items": rn["total_items"],
                },
                "emotion_naming": {
                    "source": em["source"],
                    "practice_trials": len(em["practice_trials"]),
                    "trials": len(em["trials"]),
                    "categories": em["emotion_categories"],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
