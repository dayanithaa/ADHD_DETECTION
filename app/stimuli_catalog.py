"""Fixed, documented stimulus manifests and deterministic asset builders for Tasks 4, 6, and 7.

Supports drop-in replacement with custom licensed datasets via:
- stimuli/change_detection/manifest.json
- stimuli/emotion_naming/manifest.json
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.config import STIMULI_DIR

# ---------------------------------------------------------------------------
# Task 6: Rapid Naming of Shapes and Colours (Azevedo et al. 2026 / CNAB)
# ---------------------------------------------------------------------------

def build_rapid_naming_grid(
    rows: int = 5,
    cols: int = 10,
    shapes: list[str] | None = None,
    colors: list[str] | None = None,
    seed: int = 20260810,
) -> dict[str, Any]:
    """Generate a fixed, deterministic, balanced grid of shapes and colours."""
    shapes = shapes or ["triangle", "circle", "square"]
    colors = colors or ["yellow", "green", "blue"]
    total = rows * cols

    combos = [(s, c) for s in shapes for c in colors]
    rng = random.Random(seed)

    # Build balanced pool covering all 9 shape-colour pairs evenly
    pool: list[tuple[str, str]] = []
    while len(pool) < total:
        chunk = list(combos)
        rng.shuffle(chunk)
        pool.extend(chunk)
    pool = pool[:total]

    # Rearrange greedily to prevent immediate horizontal duplicates
    ordered: list[tuple[str, str]] = []
    remaining = list(pool)
    for idx in range(total):
        prev = ordered[-1] if ordered else None
        above = ordered[idx - cols] if idx >= cols else None
        chosen_i = 0
        for i, cand in enumerate(remaining):
            if cand != prev and cand != above and (prev is None or (cand[0] != prev[0] and cand[1] != prev[1])):
                chosen_i = i
                break
        else:
            for i, cand in enumerate(remaining):
                if cand != prev and cand != above:
                    chosen_i = i
                    break
        ordered.append(remaining.pop(chosen_i))

    items = []
    for i, (shape, color) in enumerate(ordered):
        r = i // cols
        c = i % cols
        items.append(
            {
                "index": i,
                "item_id": f"RN_R{r + 1}_C{c + 1}",
                "row": r,
                "col": c,
                "shape": shape,
                "color": color,
                "expected_verbal_response": f"{color} {shape}",
            }
        )

    practice_items = [
        {"index": 0, "item_id": "RN_P1", "row": 0, "col": 0, "shape": "circle", "color": "blue", "expected_verbal_response": "blue circle"},
        {"index": 1, "item_id": "RN_P2", "row": 0, "col": 1, "shape": "triangle", "color": "yellow", "expected_verbal_response": "yellow triangle"},
        {"index": 2, "item_id": "RN_P3", "row": 0, "col": 2, "shape": "square", "color": "green", "expected_verbal_response": "green square"},
        {"index": 3, "item_id": "RN_P4", "row": 0, "col": 3, "shape": "triangle", "color": "blue", "expected_verbal_response": "blue triangle"},
        {"index": 4, "item_id": "RN_P5", "row": 0, "col": 4, "shape": "circle", "color": "yellow", "expected_verbal_response": "yellow circle"},
    ]

    return {
        "source": "fixed_documented_cnab_5x10_v1",
        "seed": seed,
        "rows": rows,
        "cols": cols,
        "total_items": total,
        "items": items,
        "practice_items": practice_items,
    }


# ---------------------------------------------------------------------------
# Task 4: Change Detection Image Pairs (Yoo et al. 2024)
# ---------------------------------------------------------------------------

_CD_PALETTE = [
    ("#D94A38", "red"),
    ("#2E7DD1", "blue"),
    ("#2FA36B", "green"),
    ("#E6B422", "yellow"),
    ("#8B5CF6", "purple"),
    ("#EB7B2D", "orange"),
    ("#16A3B8", "teal"),
    ("#D94E8F", "pink"),
]

_CD_SHAPES = ["house", "tree", "clock", "star", "mug", "car", "lamp", "book", "diamond", "balloon"]


def _draw_scene_object(draw: ImageDraw.ImageDraw, kind: str, cx: float, cy: float, size: float, fill: str) -> None:
    outline = "#1E293B"
    w = 3
    s = size
    if kind == "house":
        draw.rectangle([cx - s * 0.7, cy - s * 0.1, cx + s * 0.7, cy + s * 0.75], fill=fill, outline=outline, width=w)
        draw.polygon([(cx - s * 0.85, cy - s * 0.1), (cx, cy - s * 0.85), (cx + s * 0.85, cy - s * 0.1)], fill="#64748B", outline=outline)
        draw.rectangle([cx - s * 0.18, cy + s * 0.25, cx + s * 0.18, cy + s * 0.75], fill="#F8FAFC", outline=outline, width=2)
    elif kind == "tree":
        draw.rectangle([cx - s * 0.16, cy + s * 0.15, cx + s * 0.16, cy + s * 0.8], fill="#7C4A2D", outline=outline, width=2)
        draw.ellipse([cx - s * 0.65, cy - s * 0.8, cx + s * 0.65, cy + s * 0.3], fill=fill, outline=outline, width=w)
    elif kind == "clock":
        draw.ellipse([cx - s * 0.7, cy - s * 0.7, cx + s * 0.7, cy + s * 0.7], fill=fill, outline=outline, width=w)
        draw.ellipse([cx - s * 0.54, cy - s * 0.54, cx + s * 0.54, cy + s * 0.54], fill="#F8FAFC", outline=outline, width=2)
        draw.line([(cx, cy), (cx, cy - s * 0.35)], fill=outline, width=3)
        draw.line([(cx, cy), (cx + s * 0.28, cy + s * 0.12)], fill=outline, width=3)
    elif kind == "star":
        pts = []
        for i in range(10):
            ang = math.radians(-90 + i * 36)
            rad = s * 0.78 if i % 2 == 0 else s * 0.34
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        draw.polygon(pts, fill=fill, outline=outline)
    elif kind == "mug":
        draw.rounded_rectangle([cx - s * 0.55, cy - s * 0.5, cx + s * 0.45, cy + s * 0.65], radius=10, fill=fill, outline=outline, width=w)
        draw.arc([cx + s * 0.25, cy - s * 0.28, cx + s * 0.82, cy + s * 0.35], start=-90, end=90, fill=outline, width=4)
    elif kind == "car":
        draw.rounded_rectangle([cx - s * 0.85, cy - s * 0.1, cx + s * 0.85, cy + s * 0.45], radius=10, fill=fill, outline=outline, width=w)
        draw.polygon([(cx - s * 0.52, cy - s * 0.1), (cx - s * 0.3, cy - s * 0.55), (cx + s * 0.32, cy - s * 0.55), (cx + s * 0.55, cy - s * 0.1)], fill="#E2E8F0", outline=outline)
        draw.ellipse([cx - s * 0.62, cy + s * 0.25, cx - s * 0.22, cy + s * 0.65], fill="#0F172A", outline=outline, width=2)
        draw.ellipse([cx + s * 0.22, cy + s * 0.25, cx + s * 0.62, cy + s * 0.65], fill="#0F172A", outline=outline, width=2)
    elif kind == "lamp":
        draw.polygon([(cx - s * 0.62, cy - s * 0.05), (cx - s * 0.35, cy - s * 0.72), (cx + s * 0.35, cy - s * 0.72), (cx + s * 0.62, cy - s * 0.05)], fill=fill, outline=outline)
        draw.rectangle([cx - s * 0.08, cy - s * 0.05, cx + s * 0.08, cy + s * 0.6], fill="#475569", outline=outline, width=2)
        draw.rounded_rectangle([cx - s * 0.42, cy + s * 0.55, cx + s * 0.42, cy + s * 0.75], radius=6, fill="#334155", outline=outline, width=2)
    elif kind == "book":
        draw.rounded_rectangle([cx - s * 0.58, cy - s * 0.68, cx + s * 0.58, cy + s * 0.68], radius=6, fill=fill, outline=outline, width=w)
        draw.line([(cx - s * 0.36, cy - s * 0.68), (cx - s * 0.36, cy + s * 0.68)], fill="#F8FAFC", width=3)
        draw.rectangle([cx - s * 0.18, cy - s * 0.34, cx + s * 0.36, cy - s * 0.08], fill="#F8FAFC", outline=outline, width=2)
    elif kind == "diamond":
        pts = [(cx, cy - s * 0.78), (cx + s * 0.68, cy), (cx, cy + s * 0.78), (cx - s * 0.68, cy)]
        draw.polygon(pts, fill=fill, outline=outline)
    else:  # balloon
        draw.ellipse([cx - s * 0.55, cy - s * 0.8, cx + s * 0.55, cy + s * 0.35], fill=fill, outline=outline, width=w)
        draw.line([(cx, cy + s * 0.35), (cx, cy + s * 0.82)], fill=outline, width=3)


def ensure_change_detection_assets() -> dict[str, Any]:
    """Load custom Change Detection manifest if present, else generate fixed 15 pairs + 2 practice pairs."""
    cd_dir = STIMULI_DIR / "change_detection"
    custom_manifest = cd_dir / "manifest.json"
    if custom_manifest.exists():
        with custom_manifest.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    gen_dir = cd_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    gen_manifest = gen_dir / "manifest.json"

    img_w, img_h = 960, 600

    # 2 practice pairs + 15 experimental pairs (5 color, 5 location, 5 presence_absence)
    pair_specs = [
        # Practice pairs
        {"pair_id": "CD_PRAC_01", "is_practice": True, "category": "color", "region": "center", "seed": 1001},
        {"pair_id": "CD_PRAC_02", "is_practice": True, "category": "presence_absence", "region": "periphery", "seed": 1002},
        # 15 experimental pairs (balanced across 3 categories and center/periphery)
        {"pair_id": "CD_01", "is_practice": False, "category": "color", "region": "center", "seed": 2001},
        {"pair_id": "CD_02", "is_practice": False, "category": "location", "region": "periphery", "seed": 2002},
        {"pair_id": "CD_03", "is_practice": False, "category": "presence_absence", "region": "center", "seed": 2003},
        {"pair_id": "CD_04", "is_practice": False, "category": "color", "region": "periphery", "seed": 2004},
        {"pair_id": "CD_05", "is_practice": False, "category": "location", "region": "center", "seed": 2005},
        {"pair_id": "CD_06", "is_practice": False, "category": "presence_absence", "region": "periphery", "seed": 2006},
        {"pair_id": "CD_07", "is_practice": False, "category": "color", "region": "center", "seed": 2007},
        {"pair_id": "CD_08", "is_practice": False, "category": "location", "region": "periphery", "seed": 2008},
        {"pair_id": "CD_09", "is_practice": False, "category": "presence_absence", "region": "center", "seed": 2009},
        {"pair_id": "CD_10", "is_practice": False, "category": "color", "region": "periphery", "seed": 2010},
        {"pair_id": "CD_11", "is_practice": False, "category": "location", "region": "center", "seed": 2011},
        {"pair_id": "CD_12", "is_practice": False, "category": "presence_absence", "region": "periphery", "seed": 2012},
        {"pair_id": "CD_13", "is_practice": False, "category": "color", "region": "periphery", "seed": 2013},
        {"pair_id": "CD_14", "is_practice": False, "category": "location", "region": "periphery", "seed": 2014},
        {"pair_id": "CD_15", "is_practice": False, "category": "presence_absence", "region": "center", "seed": 2015},
    ]

    # Grid of 12 non-overlapping anchor cells (4 cols x 3 rows)
    slots = []
    for r in range(3):
        for c in range(4):
            nx = 0.14 + c * 0.24
            ny = 0.20 + r * 0.30
            is_center = (1 <= c <= 2) and (r == 1)
            slots.append({"slot_idx": r * 4 + c, "norm_x": nx, "norm_y": ny, "region": "center" if is_center else "periphery"})

    pairs_out = []
    for spec in pair_specs:
        rng = random.Random(spec["seed"])
        a_file = gen_dir / f"{spec['pair_id']}_A.png"
        b_file = gen_dir / f"{spec['pair_id']}_B.png"

        # Place 10 distinct objects across the 12 slots (leaving 2 empty slots for location shift)
        chosen_slots = rng.sample(slots, 10)
        empty_slots = [s for s in slots if s not in chosen_slots]
        shapes = list(_CD_SHAPES)
        rng.shuffle(shapes)

        objects_a = []
        for idx, slot in enumerate(chosen_slots):
            col_hex, col_name = _CD_PALETTE[idx % len(_CD_PALETTE)]
            jx = rng.uniform(-0.025, 0.025)
            jy = rng.uniform(-0.03, 0.03)
            objects_a.append(
                {
                    "obj_id": f"obj_{idx}",
                    "kind": shapes[idx],
                    "color_hex": col_hex,
                    "color_name": col_name,
                    "norm_x": round(slot["norm_x"] + jx, 4),
                    "norm_y": round(slot["norm_y"] + jy, 4),
                    "region": slot["region"],
                    "size": 44,
                }
            )

        # Pick target object matching desired region (center vs periphery)
        region_candidates = [i for i, o in enumerate(objects_a) if o["region"] == spec["region"]]
        target_idx = rng.choice(region_candidates) if region_candidates else 0
        target_obj = objects_a[target_idx]
        objects_b = [dict(o) for o in objects_a]

        target_boxes: list[dict[str, float]] = []
        change_desc = ""

        if spec["category"] == "color":
            alt_colors = [c for c in _CD_PALETTE if c[0] != target_obj["color_hex"]]
            new_hex, new_name = rng.choice(alt_colors)
            objects_b[target_idx]["color_hex"] = new_hex
            objects_b[target_idx]["color_name"] = new_name
            target_boxes.append({"norm_x": target_obj["norm_x"], "norm_y": target_obj["norm_y"], "radius_norm": 0.09})
            change_desc = f"{target_obj['kind']} color changed from {target_obj['color_name']} to {new_name}"
        elif spec["category"] == "location":
            dest_slot = rng.choice(empty_slots)
            old_x, old_y = target_obj["norm_x"], target_obj["norm_y"]
            new_x, new_y = round(dest_slot["norm_x"], 4), round(dest_slot["norm_y"], 4)
            objects_b[target_idx]["norm_x"] = new_x
            objects_b[target_idx]["norm_y"] = new_y
            # Accept clicking either original or shifted location
            target_boxes.append({"norm_x": old_x, "norm_y": old_y, "radius_norm": 0.09})
            target_boxes.append({"norm_x": new_x, "norm_y": new_y, "radius_norm": 0.09})
            change_desc = f"{target_obj['kind']} moved from ({old_x},{old_y}) to ({new_x},{new_y})"
        else:  # presence_absence
            objects_b.pop(target_idx)
            target_boxes.append({"norm_x": target_obj["norm_x"], "norm_y": target_obj["norm_y"], "radius_norm": 0.09})
            change_desc = f"{target_obj['kind']} disappeared in image B"

        if not a_file.exists() or not b_file.exists():
            for out_path, objs in ((a_file, objects_a), (b_file, objects_b)):
                img = Image.new("RGB", (img_w, img_h), "#F1F5F9")
                draw = ImageDraw.Draw(img)
                # Subtle scene room/table background cues
                draw.rectangle([0, 0, img_w, 84], fill="#E2E8F0")
                draw.line([(0, 84), (img_w, 84)], fill="#CBD5E1", width=3)
                draw.rectangle([16, 16, img_w - 16, img_h - 16], outline="#94A3B8", width=3)
                for obj in objs:
                    _draw_scene_object(
                        draw,
                        obj["kind"],
                        obj["norm_x"] * img_w,
                        obj["norm_y"] * img_h,
                        obj["size"],
                        obj["color_hex"],
                    )
                img.save(out_path, format="PNG")

        pairs_out.append(
            {
                "pair_id": spec["pair_id"],
                "is_practice": spec["is_practice"],
                "difference_category": spec["category"],
                "region": spec["region"],
                "image_a_url": f"/stimuli/change_detection/generated/{a_file.name}",
                "image_b_url": f"/stimuli/change_detection/generated/{b_file.name}",
                "width": img_w,
                "height": img_h,
                "target_regions": target_boxes,
                "correct_answer": f"{spec['category']}:{target_obj['kind']}@{target_obj['norm_x']},{target_obj['norm_y']}",
                "description": change_desc,
            }
        )

    manifest = {
        "source": "bundled_documented_v1",
        "note": "Fixed documented 15 pairs (+2 practice) covering color, location, and presence_absence across center/periphery. Replace by adding stimuli/change_detection/manifest.json.",
        "practice_pairs": [p for p in pairs_out if p["is_practice"]],
        "trial_pairs": [p for p in pairs_out if not p["is_practice"]],
    }
    with gen_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


# ---------------------------------------------------------------------------
# Task 7: Emotion Naming Facial Expression Stimulus Set (Azevedo et al. 2026)
# ---------------------------------------------------------------------------

EMOTION_CATEGORIES = ["happiness", "sadness", "anger", "fear", "surprise"]

_IDENTITIES = [
    {"id": "ID01", "skin": "#F2C6A0", "hair": "#3B2820", "shirt": "#3B82F6", "bg": "#E2E8F0"},
    {"id": "ID02", "skin": "#D99B6C", "hair": "#1F1A17", "shirt": "#10B981", "bg": "#E0F2FE"},
    {"id": "ID03", "skin": "#F7D9C4", "hair": "#7C4A2D", "shirt": "#8B5CF6", "bg": "#EDE9FE"},
    {"id": "ID04", "skin": "#B97A56", "hair": "#171717", "shirt": "#F59E0B", "bg": "#FEF3C7"},
]


def _render_expression_card(path: Path, identity: dict[str, str], emotion: str) -> None:
    """Render a clean, anatomically distinct facial expression card (no text label baked into image!)."""
    w, h = 420, 420
    img = Image.new("RGB", (w, h), identity["bg"])
    draw = ImageDraw.Draw(img)

    cx, cy = w // 2, int(h * 0.48)
    outline = "#1E293B"

    # Shoulders / neck
    draw.ellipse([cx - 125, h - 95, cx + 125, h + 75], fill=identity["shirt"], outline=outline, width=4)
    draw.rectangle([cx - 28, cy + 88, cx + 28, cy + 135], fill=identity["skin"], outline=outline, width=3)

    # Hair back
    draw.ellipse([cx - 118, cy - 128, cx + 118, cy + 55], fill=identity["hair"], outline=outline, width=4)

    # Ears
    draw.ellipse([cx - 116, cy - 18, cx - 86, cy + 28], fill=identity["skin"], outline=outline, width=3)
    draw.ellipse([cx + 86, cy - 18, cx + 116, cy + 28], fill=identity["skin"], outline=outline, width=3)

    # Face oval
    draw.ellipse([cx - 100, cy - 108, cx + 100, cy + 108], fill=identity["skin"], outline=outline, width=4)

    # Hair bangs
    draw.pieslice([cx - 104, cy - 124, cx + 104, cy - 16], start=180, end=360, fill=identity["hair"], outline=outline, width=4)

    # Nose
    draw.arc([cx - 10, cy - 4, cx + 10, cy + 24], start=20, end=160, fill="#7C543A", width=3)

    # Eyes & Eyebrows & Mouth by Ekman Action Units
    lx, rx, ey = cx - 40, cx + 40, cy - 18

    if emotion == "happiness":
        # Raised cheeks / Duchenne smile
        draw.arc([lx - 20, ey - 14, lx + 20, ey + 14], start=190, end=350, fill=outline, width=5)
        draw.arc([rx - 20, ey - 14, rx + 20, ey + 14], start=190, end=350, fill=outline, width=5)
        # Relaxed slightly arched brows
        draw.arc([lx - 24, ey - 42, lx + 22, ey - 18], start=195, end=345, fill=identity["hair"], width=6)
        draw.arc([rx - 22, ey - 42, rx + 24, ey - 18], start=195, end=345, fill=identity["hair"], width=6)
        # Rosy cheeks
        draw.ellipse([lx - 26, cy + 14, lx + 2, cy + 34], fill="#F5A3A3")
        draw.ellipse([rx - 2, cy + 14, rx + 26, cy + 34], fill="#F5A3A3")
        # Wide open smile
        draw.chord([cx - 46, cy + 24, cx + 46, cy + 84], start=0, end=180, fill="#FFFFFF", outline=outline, width=4)

    elif emotion == "sadness":
        # Drooping eyes + upturned inner brows (AU1 + AU4)
        draw.ellipse([lx - 15, ey - 12, lx + 15, ey + 12], fill="#FFFFFF", outline=outline, width=3)
        draw.ellipse([rx - 15, ey - 12, rx + 15, ey + 12], fill="#FFFFFF", outline=outline, width=3)
        draw.ellipse([lx - 6, ey - 3, lx + 6, ey + 9], fill=outline)
        draw.ellipse([rx - 6, ey - 3, rx + 6, ey + 9], fill=outline)
        # Inner brows tilted UP, outer DOWN
        draw.line([(lx - 26, ey - 20), (lx + 18, ey - 38)], fill=identity["hair"], width=6)
        draw.line([(rx - 18, ey - 38), (rx + 26, ey - 20)], fill=identity["hair"], width=6)
        # Tear drop
        draw.ellipse([lx - 18, ey + 16, lx - 6, ey + 34], fill="#60A5FA", outline="#2563EB", width=2)
        # Downward frown (AU15)
        draw.arc([cx - 38, cy + 44, cx + 38, cy + 92], start=195, end=345, fill=outline, width=5)

    elif emotion == "anger":
        # Lowered, sharply furrowed V-brows (AU4) + intense eyes + tight/gritted mouth
        draw.ellipse([lx - 15, ey - 12, lx + 15, ey + 12], fill="#FFFFFF", outline=outline, width=3)
        draw.ellipse([rx - 15, ey - 12, rx + 15, ey + 12], fill="#FFFFFF", outline=outline, width=3)
        draw.ellipse([lx - 7, ey - 6, lx + 7, ey + 8], fill=outline)
        draw.ellipse([rx - 7, ey - 6, rx + 7, ey + 8], fill=outline)
        # Sharp inward-down brows
        draw.line([(lx - 26, ey - 36), (lx + 22, ey - 16)], fill=identity["hair"], width=8)
        draw.line([(rx - 22, ey - 16), (rx + 26, ey - 36)], fill=identity["hair"], width=8)
        # Furrow lines
        draw.line([(cx - 4, ey - 22), (cx - 4, ey - 10)], fill="#7C543A", width=3)
        draw.line([(cx + 4, ey - 22), (cx + 4, ey - 10)], fill="#7C543A", width=3)
        # Tense angry open/gritted frown
        draw.rounded_rectangle([cx - 38, cy + 44, cx + 38, cy + 72], radius=8, fill="#DC2626", outline=outline, width=4)
        draw.line([(cx - 36, cy + 58), (cx + 36, cy + 58)], fill="#FFFFFF", width=5)

    elif emotion == "fear":
        # Wide-open eyes showing sclera (AU5) + raised/drawn-together brows (AU1+2+4) + horizontally stretched tense mouth (AU20)
        draw.ellipse([lx - 20, ey - 20, lx + 20, ey + 20], fill="#FFFFFF", outline=outline, width=4)
        draw.ellipse([rx - 20, ey - 20, rx + 20, ey + 20], fill="#FFFFFF", outline=outline, width=4)
        draw.ellipse([lx - 6, ey - 6, lx + 6, ey + 6], fill=outline)
        draw.ellipse([rx - 6, ey - 6, rx + 6, ey + 6], fill=outline)
        # Raised horizontal-tense brows
        draw.line([(lx - 26, ey - 32), (lx + 18, ey - 42)], fill=identity["hair"], width=6)
        draw.line([(rx - 18, ey - 42), (rx + 26, ey - 32)], fill=identity["hair"], width=6)
        # Stretched tense wavy open mouth
        draw.rounded_rectangle([cx - 42, cy + 40, cx + 42, cy + 76], radius=14, fill="#7F1D1D", outline=outline, width=4)
        draw.rectangle([cx - 30, cy + 44, cx + 30, cy + 54], fill="#FFFFFF")

    else:  # surprise
        # High arched brows (AU1+AU2) + very wide eyes (AU5) + dropped oval jaw (AU26)
        draw.ellipse([lx - 21, ey - 21, lx + 21, ey + 21], fill="#FFFFFF", outline=outline, width=4)
        draw.ellipse([rx - 21, ey - 21, rx + 21, ey + 21], fill="#FFFFFF", outline=outline, width=4)
        draw.ellipse([lx - 8, ey - 8, lx + 8, ey + 8], fill=outline)
        draw.ellipse([rx - 8, ey - 8, rx + 8, ey + 8], fill=outline)
        # High curved arches
        draw.arc([lx - 26, ey - 56, lx + 26, ey - 24], start=190, end=350, fill=identity["hair"], width=6)
        draw.arc([rx - 26, ey - 56, rx + 26, ey - 24], start=190, end=350, fill=identity["hair"], width=6)
        # Open O-shaped mouth
        draw.ellipse([cx - 24, cy + 34, cx + 24, cy + 88], fill="#7F1D1D", outline=outline, width=4)

    img.save(path, format="PNG")


def ensure_emotion_naming_assets(trial_count: int = 10, practice_trials: int = 2) -> dict[str, Any]:
    """Load custom Emotion Naming manifest if present, else generate fixed documented set."""
    em_dir = STIMULI_DIR / "emotion_naming"
    custom_manifest = em_dir / "manifest.json"
    if custom_manifest.exists():
        with custom_manifest.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    gen_dir = em_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    image_pool: dict[str, list[dict[str, str]]] = {em: [] for em in EMOTION_CATEGORIES}
    for ident in _IDENTITIES:
        for em in EMOTION_CATEGORIES:
            fname = f"{ident['id']}_{em}.png"
            fpath = gen_dir / fname
            if not fpath.exists():
                _render_expression_card(fpath, ident, em)
            image_pool[em].append(
                {
                    "image_id": f"{ident['id']}_{em}",
                    "identity_id": ident["id"],
                    "stimulus_emotion": em,
                    "image_url": f"/stimuli/emotion_naming/generated/{fname}",
                }
            )

    def _build_trials(count: int, seed: int, prefix: str, is_practice: bool) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        targets: list[str] = []
        while len(targets) < count:
            block = list(EMOTION_CATEGORIES)
            rng.shuffle(block)
            targets.extend(block)
        targets = targets[:count]

        trials = []
        for idx, target_em in enumerate(targets):
            distractor_ems = rng.sample([e for e in EMOTION_CATEGORIES if e != target_em], 3)
            trial_ems = [target_em] + distractor_ems
            rng.shuffle(trial_ems)

            # Use 4 distinct identities so participants judge expression rather than identity
            ident_order = list(range(len(_IDENTITIES)))
            rng.shuffle(ident_order)

            quadrants = ["top_left", "top_right", "bottom_left", "bottom_right"]
            faces = []
            correct_quadrant = ""
            correct_image_id = ""
            for q_idx, em in enumerate(trial_ems):
                card = dict(image_pool[em][ident_order[q_idx]])
                card["quadrant"] = quadrants[q_idx]
                faces.append(card)
                if em == target_em:
                    correct_quadrant = quadrants[q_idx]
                    correct_image_id = card["image_id"]

            trials.append(
                {
                    "trial_id": f"{prefix}_{idx + 1:02d}",
                    "is_practice": is_practice,
                    "target_emotion": target_em,
                    "prompt_text": f"Select the face showing {target_em.upper()}",
                    "correct_quadrant": correct_quadrant,
                    "correct_image_id": correct_image_id,
                    "faces": faces,
                }
            )
        return trials

    manifest = {
        "source": "bundled_documented_v1",
        "note": (
            "Fixed documented 4-identity x 5-emotion Ekman facial expression set. "
            "To use a licensed human photo dataset (e.g., KDEF, NimStim, AffectNet), "
            "place images and manifest.json in stimuli/emotion_naming/."
        ),
        "emotion_categories": EMOTION_CATEGORIES,
        "practice_trials": _build_trials(practice_trials, seed=202601, prefix="EM_PRAC", is_practice=True),
        "trials": _build_trials(trial_count, seed=202602, prefix="EM_TRIAL", is_practice=False),
    }

    gen_manifest = gen_dir / "manifest.json"
    with gen_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
