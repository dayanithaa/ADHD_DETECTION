"""Download official Phase 2 model artifacts into models/.

Artifacts downloaded:
1. Google MediaPipe Face Landmarker (float16):
   models/face_landmarker.task
2. Toisoul et al. (2021) face-analysis/emonet:
   - models/emonet/emonet_arch.py (official PyTorch architecture)
   - models/emonet/emonet_8.pth   (official 8-class + valence/arousal checkpoint)
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
EMONET_DIR = MODELS_DIR / "emonet"

DOWNLOADS = [
    (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODELS_DIR / "face_landmarker.task",
    ),
    (
        "https://raw.githubusercontent.com/face-analysis/emonet/master/emonet/models/emonet.py",
        EMONET_DIR / "emonet_arch.py",
    ),
    (
        "https://raw.githubusercontent.com/face-analysis/emonet/master/pretrained/emonet_8.pth",
        EMONET_DIR / "emonet_8.pth",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EMONET_DIR.mkdir(parents=True, exist_ok=True)

    for url, dst in DOWNLOADS:
        if dst.exists() and dst.stat().st_size > 1024:
            print(f"[SKIP] {dst.relative_to(ROOT)} already exists ({dst.stat().st_size:,} bytes)")
            continue
        print(f"[DOWNLOADING] {url} -> {dst.relative_to(ROOT)}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        dst.write_bytes(data)
        print(f"[OK] {dst.relative_to(ROOT)} ({len(data):,} bytes, sha256={sha256_file(dst)[:12]}...)")


if __name__ == "__main__":
    main()
