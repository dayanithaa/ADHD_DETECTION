"""Video upload handling, guaranteed MP4 normalization, and MP4 inspection via imageio-ffmpeg."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg


def get_ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_mp4(mp4_path: Path) -> dict[str, Any]:
    """Inspect a saved MP4 using bundled ffmpeg stderr stream diagnostics."""
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-i", str(mp4_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr or ""

    info: dict[str, Any] = {
        "valid": False,
        "file_size_bytes": mp4_path.stat().st_size if mp4_path.exists() else 0,
        "codec": "",
        "resolution": "",
        "width": None,
        "height": None,
        "fps": None,
        "duration_sec": None,
    }

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if dur_match:
        h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
        info["duration_sec"] = round(h * 3600 + m * 60 + s, 3)

    vid_match = re.search(r"Video:\s*([A-Za-z0-9_]+).*?,\s*(\d{2,5})x(\d{2,5})", stderr)
    if vid_match:
        info["codec"] = vid_match.group(1)
        info["width"] = int(vid_match.group(2))
        info["height"] = int(vid_match.group(3))
        info["resolution"] = f"{info['width']}x{info['height']}"
        info["valid"] = info["file_size_bytes"] > 0

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
    if fps_match:
        info["fps"] = float(fps_match.group(1))

    return info


def save_and_normalize_mp4(
    raw_bytes: bytes,
    target_mp4_path: Path,
    mime_type: str = "",
) -> dict[str, Any]:
    """Save uploaded recording as a valid, playable standard MP4 (preserving quality).

    If the browser already recorded H.264 MP4 (`video/mp4`), we fast-remux with
    `-movflags +faststart` to guarantee clean moov atom & universal playability without
    re-encoding quality loss. If the browser emitted WebM (VP8/VP9), we transcode at
    high quality (CRF 18, yuv420p) to standard H.264 MP4.
    """
    target_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    is_mp4_input = "mp4" in (mime_type or "").lower()
    raw_ext = ".mp4" if is_mp4_input else ".webm"
    raw_tmp = target_mp4_path.with_name(f"{target_mp4_path.stem}.raw{raw_ext}")
    raw_tmp.write_bytes(raw_bytes)

    ffmpeg = get_ffmpeg_exe()
    transcoded = False

    try:
        if is_mp4_input:
            # First try lossless remux with faststart
            cmd_copy = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-i",
                str(raw_tmp),
                "-c:v",
                "copy",
                "-an",
                "-movflags",
                "+faststart",
                str(target_mp4_path),
            ]
            res = subprocess.run(cmd_copy, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
            if res.returncode != 0 or not target_mp4_path.exists() or target_mp4_path.stat().st_size == 0:
                # Fallback to high-quality H.264 encode
                transcoded = True
                _encode_h264(ffmpeg, raw_tmp, target_mp4_path)
        else:
            transcoded = True
            _encode_h264(ffmpeg, raw_tmp, target_mp4_path)
    finally:
        if raw_tmp.exists():
            raw_tmp.unlink(missing_ok=True)

    probe = probe_mp4(target_mp4_path)
    probe["transcoded_to_mp4"] = transcoded
    probe["original_mime_type"] = mime_type
    return probe


def _encode_h264(ffmpeg: str, src: Path, dst: Path) -> None:
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "vfr",
        "-an",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg MP4 conversion failed: {res.stderr[-600:]}")
