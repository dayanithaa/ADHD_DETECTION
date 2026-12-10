"""Download and set up OpenFace 2.2.0 (Win x64) + CEN patch-expert models into tools/openface/."""

from __future__ import annotations

import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
OPENFACE_DIR = TOOLS_DIR / "openface"
ZIP_PATH = TOOLS_DIR / "OpenFace_2.2.0_win_x64.zip"

RELEASE_URL = "https://github.com/TadasBaltrusaitis/OpenFace/releases/download/OpenFace_2.2.0/OpenFace_2.2.0_win_x64.zip"

# Official HuggingFace / Dropbox mirrors for the 4 CEN patch-expert .dat files if OneDrive fails
PATCH_EXPERT_FILES = [
    "cen_patches_0.25_of.dat",
    "cen_patches_0.35_of.dat",
    "cen_patches_0.50_of.dat",
    "cen_patches_1.00_of.dat",
]


def _download_file(url: str, dst: Path, label: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOADING] {label} from {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        total = resp.headers.get("Content-Length")
        total_int = int(total) if total and total.isdigit() else 0
        downloaded = 0
        next_report = 10 * 1024 * 1024
        tmp = dst.with_suffix(dst.suffix + ".part")
        with tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    mb = downloaded / (1024 * 1024)
                    if total_int > 0:
                        pct = (downloaded / total_int) * 100.0
                        print(f"  ... {mb:.1f} MB ({pct:.0f}%)", flush=True)
                    else:
                        print(f"  ... {mb:.1f} MB", flush=True)
                    next_report += 10 * 1024 * 1024
        tmp.replace(dst)
    print(f"[OK] {dst.relative_to(ROOT)} ({dst.stat().st_size:,} bytes)", flush=True)


def extract_openface_zip() -> None:
    exe = OPENFACE_DIR / "FeatureExtraction.exe"
    if exe.exists():
        print(f"[SKIP] OpenFace binary already extracted at {exe.relative_to(ROOT)}", flush=True)
        return

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 10_000_000:
        _download_file(RELEASE_URL, ZIP_PATH, "OpenFace_2.2.0_win_x64.zip")

    print(f"[EXTRACTING] {ZIP_PATH.name} -> {OPENFACE_DIR.relative_to(ROOT)}", flush=True)
    extract_tmp = TOOLS_DIR / "_openface_extract"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(extract_tmp)

    # Locate folder containing FeatureExtraction.exe inside archive
    found = list(extract_tmp.rglob("FeatureExtraction.exe"))
    if not found:
        raise RuntimeError("FeatureExtraction.exe not found inside OpenFace zip archive!")
    src_root = found[0].parent

    if OPENFACE_DIR.exists():
        shutil.rmtree(OPENFACE_DIR)
    shutil.move(str(src_root), str(OPENFACE_DIR))
    shutil.rmtree(extract_tmp, ignore_errors=True)
    ZIP_PATH.unlink(missing_ok=True)
    print(f"[OK] Extracted OpenFace to {OPENFACE_DIR.relative_to(ROOT)}", flush=True)


def download_patch_experts() -> None:
    pe_dir = OPENFACE_DIR / "model" / "patch_experts"
    pe_dir.mkdir(parents=True, exist_ok=True)

    # Parse URLs directly from official bundled download_models.ps1
    ps1 = OPENFACE_DIR / "download_models.ps1"
    ps1_text = ps1.read_text(encoding="utf-8", errors="ignore") if ps1.exists() else ""

    # Official URLs extracted from download_models.ps1 (Dropbox + OneDrive)
    url_map: dict[str, list[str]] = {f: [] for f in PATCH_EXPERT_FILES}
    for fname in PATCH_EXPERT_FILES:
        # Find lines mentioning fname or URLs near it in download_models.ps1
        matches = re.findall(r'https?://[^\s"\'<>]+', ps1_text)
        # Keep lines that pair URL with fname
        for line in ps1_text.splitlines():
            if fname in line:
                urls = re.findall(r'https?://[^\s"\'<>]+', line)
                url_map[fname].extend(urls)
        # Also add well-known official HuggingFace mirror of TadasBaltrusaitis OpenFace CEN models as backup
        url_map[fname].append(f"https://huggingface.co/datasets/TadasBaltrusaitis/OpenFace/resolve/main/{fname}")

    # Also inspect download_models.ps1 multiline blocks
    blocks = re.findall(r'Invoke-WebRequest[^\n]*', ps1_text)
    for blk in blocks:
        for fname in PATCH_EXPERT_FILES:
            if fname in blk:
                for u in re.findall(r'https?://[^\s"\'<>]+', blk):
                    if u not in url_map[fname]:
                        url_map[fname].insert(0, u)

    # Check variable assignments like $url = "..." followed by OutFile ... fname
    var_urls = dict(re.findall(r'(\$[A-Za-z0-9_]+)\s*=\s*"(https?://[^"]+)"', ps1_text))
    for line in ps1_text.splitlines():
        for fname in PATCH_EXPERT_FILES:
            if fname in line:
                for vname, vurl in var_urls.items():
                    if vname in line and vurl not in url_map[fname]:
                        url_map[fname].insert(0, vurl)

    for fname in PATCH_EXPERT_FILES:
        dst = pe_dir / fname
        if dst.exists() and dst.stat().st_size > 5_000_000:
            print(f"[SKIP] {dst.relative_to(ROOT)} already present ({dst.stat().st_size:,} bytes)", flush=True)
            continue

        success = False
        last_err = None
        for url in url_map[fname]:
            try:
                _download_file(url, dst, fname)
                if dst.exists() and dst.stat().st_size > 5_000_000:
                    success = True
                    break
                else:
                    print(f"[WARN] Downloaded file too small ({dst.stat().st_size if dst.exists() else 0} bytes), trying next mirror...", flush=True)
                    dst.unlink(missing_ok=True)
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Failed from {url}: {exc}", flush=True)

        if not success:
            raise RuntimeError(
                f"Could not download {fname}. Last error: {last_err}. "
                f"Inspect {ps1} to verify current mirrors."
            )


def main() -> None:
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    extract_openface_zip()
    download_patch_experts()
    print("[SUCCESS] OpenFace 2.2.0 and all CEN patch-expert models are ready!", flush=True)


if __name__ == "__main__":
    main()
