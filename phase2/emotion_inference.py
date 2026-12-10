"""Step 4: EmoNet facial-expression inference (Toisoul et al., 2021 — face-analysis/emonet).

Verified checkpoint inspection (`models/emonet/emonet_arch.py` & `models/emonet/emonet_8.pth`):
- Architecture: EmoNet(n_expression=8) with FAN hourglass backbone + attention mask.
- Input preprocessing: Face crop resized to 256x256 RGB float32 scaled to [0.0, 1.0], CHW layout.
- Output format: Dictionary with:
  * `expression`: RAW UNNORMALIZED LOGITS of length 8 -> converted via softmax.
  * `valence`: continuous scalar clamped to [-1.0, 1.0].
  * `arousal`: continuous scalar clamped to [-1.0, 1.0].
- Class schema (8 classes):
  0: neutral, 1: happiness, 2: sadness, 3: surprise, 4: fear, 5: disgust, 6: anger, 7: contempt.
  Covers all 5 Azevedo et al. (2026) target emotions (happiness, sadness, anger, fear, surprise)
  while preserving `neutral`, `disgust`, and `contempt` separately (never folding neutral or
  missing-face frames into another class).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from phase2.config import EMONET_8_CLASSES, EMONET_DIR

EMONET_INPUT_SIZE = 256


def _load_emonet_class(arch_path: Path):
    """Dynamically load EmoNet from models/emonet/emonet_arch.py without leaking nn.InstanceNorm2d patch."""
    import torch.nn as nn

    orig_instancenorm = nn.InstanceNorm2d
    try:
        spec = importlib.util.spec_from_file_location("emonet_official_arch", str(arch_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module spec from {arch_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.EmoNet, orig_instancenorm
    finally:
        # Restore global torch.nn.InstanceNorm2d immediately after module load
        nn.InstanceNorm2d = orig_instancenorm


def crop_face_for_emonet(
    rgb_frame: np.ndarray,
    bbox_x: float,
    bbox_y: float,
    bbox_w: float,
    bbox_h: float,
    pad_ratio: float = 0.25,
) -> np.ndarray | None:
    """Crop padded square face region from RGB frame and resize to 256x256 uint8 RGB."""
    from PIL import Image

    if not all(np.isfinite([bbox_x, bbox_y, bbox_w, bbox_h])) or bbox_w <= 4 or bbox_h <= 4:
        return None
    h_img, w_img = rgb_frame.shape[:2]
    cx = bbox_x + bbox_w / 2.0
    cy = bbox_y + bbox_h / 2.0
    side = max(bbox_w, bbox_h) * (1.0 + 2.0 * pad_ratio)
    x1 = max(0, int(round(cx - side / 2.0)))
    y1 = max(0, int(round(cy - side / 2.0)))
    x2 = min(w_img, int(round(cx + side / 2.0)))
    y2 = min(h_img, int(round(cy + side / 2.0)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = rgb_frame[y1:y2, x1:x2]
    pil_crop = Image.fromarray(crop).resize((EMONET_INPUT_SIZE, EMONET_INPUT_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(pil_crop, dtype=np.uint8)


class EmoNetExtractor:
    """Runs official Toisoul et al. (2021) EmoNet (emonet_8.pth) on valid participant face frames."""

    def __init__(
        self,
        checkpoint_path: Path,
        arch_path: Path | None = None,
        device: str = "cpu",
        batch_size: int = 16,
        pad_ratio: float = 0.25,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.arch_path = Path(arch_path) if arch_path is not None else (EMONET_DIR / "emonet_arch.py")
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.pad_ratio = float(pad_ratio)
        self.available = False
        self.unavailable_reason = ""
        self.model = None
        self.schema_info = {
            "model_name": "Toisoul_et_al_2021_EmoNet_8",
            "checkpoint": str(self.checkpoint_path),
            "classes": dict(EMONET_8_CLASSES),
            "raw_output_type": "logits",
            "probability_conversion": "torch.softmax(logits, dim=1)",
            "supports_valence_arousal": True,
            "input_size": [EMONET_INPUT_SIZE, EMONET_INPUT_SIZE],
            "input_normalization": "RGB float32 in [0.0, 1.0]",
            "substitution_note": "Model substitution for Azevedo et al. (2026) HSE-AffectNet; not an identical checkpoint.",
        }

        if not self.checkpoint_path.exists():
            self.unavailable_reason = f"EmoNet checkpoint not found: {self.checkpoint_path}"
            return
        if not self.arch_path.exists():
            self.unavailable_reason = f"EmoNet architecture file not found: {self.arch_path}"
            return

        try:
            import torch
            import torch.nn as nn

            EmoNetCls, orig_instancenorm = _load_emonet_class(self.arch_path)
            # Temporarily apply the official architecture's BatchNorm2d alias ONLY while instantiating EmoNet
            nn.InstanceNorm2d = nn.BatchNorm2d
            try:
                net = EmoNetCls(n_expression=8)
            finally:
                nn.InstanceNorm2d = orig_instancenorm

            state = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            cleaned_state = {k.replace("module.", ""): v for k, v in state.items()}
            net.load_state_dict(cleaned_state, strict=False)
            net.to(self.device)
            net.eval()
            self.model = net
            self.available = True
        except Exception as exc:
            self.unavailable_reason = f"Failed to load EmoNet checkpoint: {exc}"

    @staticmethod
    def _empty_row() -> dict[str, Any]:
        row: dict[str, Any] = {
            "emonet_valid": False,
            "emonet_predicted_emotion": "",
            "emonet_confidence": np.nan,
            "emonet_valence": np.nan,
            "emonet_arousal": np.nan,
        }
        for cls_name in EMONET_8_CLASSES.values():
            row[f"emonet_prob_{cls_name}"] = np.nan
        return row

    def predict_crops(self, crops_rgb_256: list[np.ndarray]) -> list[dict[str, Any]]:
        """Run batched EmoNet inference on preprocessed 256x256 RGB uint8 face crops."""
        if not self.available or self.model is None or not crops_rgb_256:
            return [self._empty_row() for _ in crops_rgb_256]

        import torch

        results: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(crops_rgb_256), self.batch_size):
                batch_imgs = crops_rgb_256[start : start + self.batch_size]
                arr = np.stack(batch_imgs, axis=0).astype(np.float32) / 255.0  # (B, H, W, 3) in [0, 1]
                arr = np.transpose(arr, (0, 3, 1, 2))  # (B, 3, 256, 256)
                tensor = torch.from_numpy(arr).to(self.device)
                out = self.model(tensor)

                logits = out["expression"]  # Raw unnormalized logits (B, 8)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                val = torch.clamp(out["valence"], -1.0, 1.0).cpu().numpy()
                aro = torch.clamp(out["arousal"], -1.0, 1.0).cpu().numpy()

                for b_i in range(len(batch_imgs)):
                    p_vec = probs[b_i]
                    pred_idx = int(np.argmax(p_vec))
                    pred_label = EMONET_8_CLASSES[pred_idx]
                    row = self._empty_row()
                    row["emonet_valid"] = True
                    row["emonet_predicted_emotion"] = pred_label
                    row["emonet_confidence"] = round(float(p_vec[pred_idx]), 6)
                    row["emonet_valence"] = round(float(val[b_i]), 5)
                    row["emonet_arousal"] = round(float(aro[b_i]), 5)
                    for idx_c, cls_name in EMONET_8_CLASSES.items():
                        row[f"emonet_prob_{cls_name}"] = round(float(p_vec[idx_c]), 6)
                    results.append(row)
        return results

    def process_video_frames(
        self,
        rgb_frames: list[np.ndarray],
        mp_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Run EmoNet ONLY on frames with valid MediaPipe face detections; invalid frames stay empty."""
        n = len(rgb_frames)
        output = [self._empty_row() for _ in range(n)]
        if not self.available or self.model is None:
            return output

        valid_indices: list[int] = []
        valid_crops: list[np.ndarray] = []

        for i in range(n):
            mp_r = mp_rows[i] if i < len(mp_rows) else {}
            if not mp_r.get("mp_face_valid"):
                continue
            crop = crop_face_for_emonet(
                rgb_frames[i],
                bbox_x=float(mp_r.get("mp_bbox_x", np.nan)),
                bbox_y=float(mp_r.get("mp_bbox_y", np.nan)),
                bbox_w=float(mp_r.get("mp_bbox_w", np.nan)),
                bbox_h=float(mp_r.get("mp_bbox_h", np.nan)),
                pad_ratio=self.pad_ratio,
            )
            if crop is not None:
                valid_indices.append(i)
                valid_crops.append(crop)

        if valid_crops:
            preds = self.predict_crops(valid_crops)
            for idx, pred in zip(valid_indices, preds):
                output[idx] = pred
        return output
