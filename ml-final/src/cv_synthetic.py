"""Synthetic Kazakhstani license plate generator for ML training and EDA.

The real project contains 50 annotated photographs of Kazakhstani plates
(44 close-up photographs + 6 street scenes).  That is enough for evaluation and
EDA, but not enough to train a character classifier from scratch.  This module
renders realistic synthetic plates following the four main KZ layouts, applies
photometric/geometric corruption and exports character crops (32x32, grayscale)
for classical ML and CNN experiments.
"""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (
    ALPHABET,
    CHAR_TO_IDX,
    DATA_DIR,
    DIGITS,
    FONTS_DIR,
    KZ_REGIONS_2012,
    KZ_REGIONS_PRE2012,
    LETTERS,
    ML_ROOT,
)

SYSTEM_DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SYSTEM_DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

FONT_FILES = [
    ("bebas", str(FONTS_DIR / "BebasNeue-Regular.ttf")),
    ("oswald", str(FONTS_DIR / "Oswald-Bold.ttf")),
    ("dejavu", SYSTEM_DEJAVU_BOLD),
]

# Four layouts covering the overwhelming majority of KZ plates
PLATE_FORMATS = [
    {
        "name": "standard_2012",
        "weight": 0.52,
        "pattern": "###LLL",  # + region code ## drawn in the right box
        "region_2012": True,
        "blue_band": True,
        "separators": [],
    },
    {
        "name": "legal_entity_2012",
        "weight": 0.14,
        "pattern": "###LL",
        "region_2012": True,
        "blue_band": True,
        "separators": [],
    },
    {
        "name": "pre2012_standard",
        "weight": 0.22,
        "pattern": "L###LLL",
        "region_2012": False,
        "blue_band": False,
        "separators": [1, 4],
    },
    {
        "name": "pre2012_company",
        "weight": 0.12,
        "pattern": "L###LL",
        "region_2012": False,
        "blue_band": False,
        "separators": [1, 4],
    },
]

REGION_CODES_2012 = list(KZ_REGIONS_2012.keys())
REGION_LETTERS_PRE2012 = list(KZ_REGIONS_PRE2012.keys())

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    font = ImageFont.truetype(path, size)
    # Variable fonts (Oswald) accept a weight axis; try to make it bold.
    if "Oswald" in path:
        try:
            font.set_variation_by_axes([700])
        except Exception:
            pass
    _FONT_CACHE[key] = font
    return font


@dataclass
class PlateSpec:
    plate_id: int
    split: int  # 0=train, 1=val, 2=test
    fmt: Dict
    font_name: str
    font_path: str
    text: str  # pretty text with spaces, e.g. "143 ABA 12"
    main_text: str
    region_text: str
    chars: List[Dict]  # [{"ch": ..., "bbox": (x1, y1, x2, y2), "is_region": bool}, ...]


def _sample_chars(rng: random.Random, pattern: str) -> str:
    out = []
    for p in pattern:
        if p == "#":
            out.append(rng.choice(DIGITS))
        elif p == "L":
            out.append(rng.choice(LETTERS))
        else:
            raise ValueError(f"Unknown pattern token {p!r}")
    return "".join(out)


def _format_plate_text(fmt: Dict, main_text: str, region_text: str) -> str:
    if fmt["name"] == "standard_2012":
        return f"{main_text[:3]} {main_text[3:]} {region_text}"
    if fmt["name"] == "legal_entity_2012":
        return f"{main_text[:3]} {main_text[3:]} {region_text}"
    if fmt["name"] == "pre2012_standard":
        return f"{main_text[0]} {main_text[1:4]} {main_text[4:]}"
    if fmt["name"] == "pre2012_company":
        return f"{main_text[0]} {main_text[1:4]} {main_text[4:]}"
    return f"{main_text} {region_text}".strip()


def _pick_font(rng: random.Random) -> Tuple[str, str]:
    # Bebas/Oswald are condensed and resemble GOST plate lettering more closely.
    names = [f[0] for f in FONT_FILES]
    weights = [0.50, 0.30, 0.20]
    idx = rng.choices(range(len(names)), weights=weights, k=1)[0]
    return names[idx], FONT_FILES[idx][1]


def _draw_character(
    draw: ImageDraw.ImageDraw,
    x: float,
    cy: float,
    ch: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
) -> Tuple[int, int, int, int]:
    """Draw a character centred vertically around cy and return its ink bbox."""
    bbox = draw.textbbox((0, 0), ch, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    top = int(round(cy - h / 2 - bbox[1]))
    left = int(round(x - bbox[0]))
    draw.text((left, top), ch, font=font, fill=fill)
    ink = draw.textbbox((left, top), ch, font=font)
    return int(ink[0]), int(ink[1]), int(ink[2]), int(ink[3])


def render_plate(spec: PlateSpec, rng: random.Random) -> Image.Image:
    """Render a clean synthetic KZ plate; fills spec.chars with ink bboxes."""
    W, H = 640, 180
    bg_val = rng.randint(238, 254)
    # slight warm/cool tint
    tint = rng.randint(-4, 4)
    bg = (max(0, min(255, bg_val + tint)), max(0, min(255, bg_val)), max(0, min(255, bg_val - tint)))
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    fmt = spec.fmt
    band_w = 78 if fmt["blue_band"] else 0
    region_w = 0

    if fmt["blue_band"]:
        blue = rng.choice([(9, 94, 168), (12, 108, 190), (14, 88, 156)])
        draw.rounded_rectangle([5, 5, band_w, H - 5], radius=10, fill=blue)
        # Simplified state emblem + KZ lettering
        gold = (246, 205, 70)
        font_kz = _load_font(SYSTEM_DEJAVU_BOLD, 34)
        bbox = draw.textbbox((0, 0), "KZ", font=font_kz)
        tw = bbox[2] - bbox[0]
        draw.text((band_w / 2 - tw / 2, H - 52), "KZ", font=font_kz, fill=gold)
        sun_r = 11
        cx, cy = band_w // 2, 52
        draw.ellipse([cx - sun_r, cy - sun_r, cx + sun_r, cy + sun_r], outline=gold, width=4)
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=gold)

    if fmt["region_2012"]:
        region_w = 104
        rx1 = W - region_w
        draw.rounded_rectangle([5, 5, W - 5, H - 5], radius=12, outline=(22, 22, 22), width=5)
        draw.line([(rx1, 10), (rx1, H - 10)], fill=(22, 22, 22), width=4)
    else:
        rx1 = W
        draw.rounded_rectangle([5, 5, W - 5, H - 5], radius=12, outline=(22, 22, 22), width=5)

    # Main font size jitter
    base_size = rng.randint(94, 108)
    if fmt["name"] == "pre2012_standard":
        base_size = rng.randint(86, 100)
    font = _load_font(spec.font_path, base_size)
    fill = (rng.randint(12, 42),) * 3

    main_left = band_w + 22
    main_right = rx1 - 20
    main_cy = H / 2 + rng.uniform(-3, 3)

    # Letter spacing / layout
    chars = list(spec.main_text)
    sep_after = set(fmt["separators"])
    widths = []
    for ch in chars:
        bb = draw.textbbox((0, 0), ch, font=font)
        widths.append(bb[2] - bb[0])
    gap = rng.uniform(4, 10)
    group_gap = rng.uniform(16, 30)
    total_w = sum(widths) + gap * (len(chars) - 1 - len(sep_after))
    total_w += group_gap * len(sep_after)
    avail = main_right - main_left
    # Slightly compress layout if it would overflow
    scale_x = 1.0
    if total_w > avail:
        scale_x = avail / total_w
    x = main_left + max(0, (avail - total_w * scale_x) / 2)
    for i, ch in enumerate(chars):
        # tiny vertical jitter, as on worn/stamped plates
        cy = main_cy + rng.uniform(-2.0, 2.0)
        bb = _draw_character(draw, x, cy, ch, font, fill)
        spec.chars.append({"ch": ch, "bbox": bb, "is_region": False})
        x += widths[i] * scale_x + gap * scale_x
        if i + 1 in sep_after:
            x += group_gap * scale_x

    if fmt["region_2012"]:
        rsize = rng.randint(70, 82)
        rfont = _load_font(spec.font_path, rsize)
        rchars = list(spec.region_text)
        rbbs = [draw.textbbox((0, 0), c, font=rfont) for c in rchars]
        rw = sum(b[2] - b[0] for b in rbbs) + 8
        rx = rx1 + (region_w - rw) / 2
        rcy = H / 2 + rng.uniform(-2, 2)
        for ch, b in zip(rchars, rbbs):
            bb = _draw_character(draw, rx, rcy, ch, rfont, fill)
            spec.chars.append({"ch": ch, "bbox": bb, "is_region": True})
            rx += (b[2] - b[0]) + 8

    # Plate screws (small distraction for robustness)
    if rng.random() < 0.55:
        screw_x = [W // 2] if fmt["region_2012"] else [W // 3, 2 * W // 3]
        for sx in screw_x:
            sy = 14 if rng.random() < 0.5 else H - 16
            r = rng.randint(3, 5)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(120, 120, 125), outline=(70, 70, 75))

    return img


def make_char_crop(
    plate_img: Image.Image, bbox: Sequence[int], rng: random.Random, hard: bool = False
) -> np.ndarray:
    """Crop one glyph from the rendered plate, corrupt it and return 32x32 uint8."""
    x1, y1, x2, y2 = bbox
    pad_x = int((x2 - x1) * rng.uniform(0.12, 0.30)) + 2
    pad_y = int((y2 - y1) * rng.uniform(0.10, 0.22)) + 2
    W, H = plate_img.size
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(W, x2 + pad_x)
    cy2 = min(H, y2 + pad_y)
    arr = np.array(plate_img.crop((cx1, cy1, cx2, cy2)).convert("L"))
    if arr.size == 0:
        arr = np.full((12, 12), 255, dtype=np.uint8)

    bg = int(np.clip(np.percentile(arr, 92) + rng.randint(-8, 4), 190, 255))
    h, w = arr.shape
    side = int(max(h, w) * rng.uniform(1.05, 1.25)) + 2
    canvas = np.full((side, side), bg, dtype=np.uint8)
    oy = (side - h) // 2 + rng.randint(-2, 2)
    ox = (side - w) // 2 + rng.randint(-2, 2)
    oy = int(np.clip(oy, 0, side - h))
    ox = int(np.clip(ox, 0, side - w))
    canvas[oy : oy + h, ox : ox + w] = arr

    # --- Geometric corruption -------------------------------------------
    angle = rng.uniform(-7.0, 7.0) * (1.5 if hard else 1.0)
    shear = rng.uniform(-0.08, 0.08) * (1.5 if hard else 1.0)
    scale = rng.uniform(0.86, 1.12)
    tx = rng.uniform(-0.07, 0.07) * side
    ty = rng.uniform(-0.07, 0.07) * side
    M = cv2.getRotationMatrix2D((side / 2, side / 2), angle, scale)
    M[0, 1] += shear
    M[0, 2] += tx
    M[1, 2] += ty
    warped = cv2.warpAffine(
        canvas,
        M,
        (side, side),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg,
    )

    # --- Photometric / sensor corruption --------------------------------
    img = warped.astype(np.float32)
    # brightness / contrast / gamma
    alpha = rng.uniform(0.72, 1.25)
    beta = rng.uniform(-28, 22)
    img = (img - 128.0) * alpha + 128.0 + beta
    if rng.random() < 0.35:
        gamma = rng.uniform(0.75, 1.35)
        img = 255.0 * np.clip(img, 0, 255) ** gamma / (255.0 ** gamma)
    img = np.clip(img, 0, 255)

    # blur
    if rng.random() < (0.55 if hard else 0.30):
        sigma = rng.uniform(0.5, 1.8 if hard else 1.2)
        k = int(max(3, round(sigma * 4) | 1))
        img = cv2.GaussianBlur(img, (k, k), sigma)
    if rng.random() < (0.25 if hard else 0.12):
        klen = rng.choice([3, 5, 7, 9])
        kernel = np.zeros((klen, klen), np.float32)
        kernel[klen // 2, :] = 1.0 / klen
        ang = rng.uniform(0, 180)
        Mrot = cv2.getRotationMatrix2D((klen / 2, klen / 2 - 0.5), ang, 1.0)
        kernel = cv2.warpAffine(kernel, Mrot, (klen, klen))
        kernel /= max(kernel.sum(), 1e-6)
        img = cv2.filter2D(img, -1, kernel)

    # sensor noise
    if rng.random() < (0.75 if hard else 0.50):
        std = rng.uniform(3, 22 if hard else 12)
        img = img + np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, std, img.shape)

    # downscale-upscale (far camera / low resolution)
    if rng.random() < (0.55 if hard else 0.28):
        factor = rng.uniform(0.35, 0.75 if hard else 0.9)
        small = cv2.resize(img, (max(4, int(side * factor)), max(4, int(side * factor))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (side, side), interpolation=cv2.INTER_LINEAR)

    img = np.clip(img, 0, 255).astype(np.uint8)

    # occlusion / dirt
    if rng.random() < (0.16 if hard else 0.06):
        oh = rng.randint(2, max(3, int(side * 0.18)))
        ow = rng.randint(2, max(3, int(side * 0.25)))
        oxx = rng.randint(0, max(1, side - ow))
        oyy = rng.randint(0, max(1, side - oh))
        img[oyy : oyy + oh, oxx : oxx + ow] = rng.randint(20, 90)
    if rng.random() < 0.08:
        # dirt specks
        for _ in range(rng.randint(1, 5)):
            px = rng.randint(0, side - 1)
            py = rng.randint(0, side - 1)
            img[py, px] = rng.randint(80, 200)

    # JPEG artifacts
    if rng.random() < 0.25:
        q = rng.randint(35, 85)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    # --- Normalize to 32x32 with a small border -------------------------
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    out = np.full((32, 32), bg, dtype=np.uint8)
    out[2:30, 2:30] = img
    return out


def make_plate_spec(plate_id: int, split: int, rng: random.Random) -> PlateSpec:
    fmt = rng.choices(PLATE_FORMATS, weights=[f["weight"] for f in PLATE_FORMATS], k=1)[0]
    main_text = _sample_chars(rng, fmt["pattern"])
    if fmt["region_2012"]:
        region_text = rng.choice(REGION_CODES_2012)
    else:
        # region letter is the first character for pre-2012 plates
        region_text = main_text[0]
    font_name, font_path = _pick_font(rng)
    text = _format_plate_text(fmt, main_text, region_text)
    return PlateSpec(
        plate_id=plate_id,
        split=split,
        fmt=fmt,
        font_name=font_name,
        font_path=font_path,
        text=text,
        main_text=main_text,
        region_text=region_text,
        chars=[],
    )


def generate_synthetic_char_dataset(
    n_plates: int = 3600,
    seed: int = 42,
    out_npz: Optional[Path] = None,
    out_plates_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    sample_count: int = 24,
) -> Dict[str, object]:
    """Generate synthetic plates, character crops and metadata.

    Split is done at plate level: 70% train, 15% val, 15% test (no leakage).
    Returns summary statistics.
    """
    rng = random.Random(seed)
    rng_splits = random.Random(seed + 1)
    rng_fonts = random.Random(seed + 2)

    # Deterministic plate-level split, stratified by format
    split_plan: List[int] = []
    # Round-robin 0,1,2,... pattern within shuffled indices gives ~70/15/15
    split_cycle = [0] * 14 + [1] * 3 + [2] * 3  # 70% / 15% / 15%
    for _ in range(n_plates):
        split_plan.append(rng_splits.choice(split_cycle))

    X: List[np.ndarray] = []
    y: List[int] = []
    plate_ids: List[int] = []
    splits: List[int] = []
    positions: List[int] = []
    is_letters: List[int] = []
    is_regions: List[int] = []
    fmt_codes: List[int] = []
    font_codes: List[int] = []

    fmt_index = {f["name"]: i for i, f in enumerate(PLATE_FORMATS)}
    font_index = {f[0]: i for i, f in enumerate(FONT_FILES)}

    plate_rows = []
    sample_imgs: List[Tuple[str, Image.Image]] = []

    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)

    for pid in range(n_plates):
        split = split_plan[pid]
        spec = make_plate_spec(pid, split, rng)
        img = render_plate(spec, rng)

        # Save sample plates (spread across formats/splits)
        if sample_dir is not None and len(sample_imgs) < sample_count and pid % max(1, n_plates // sample_count) == 0:
            sample_imgs.append((spec.text, img.copy()))

        for pos, item in enumerate(spec.chars):
            ch = item["ch"]
            hard = rng.random() < 0.12
            crop = make_char_crop(img, item["bbox"], rng, hard=hard)
            X.append(crop)
            y.append(CHAR_TO_IDX[ch])
            plate_ids.append(pid)
            splits.append(split)
            positions.append(pos)
            is_letters.append(1 if ch in LETTERS else 0)
            is_regions.append(1 if item["is_region"] else 0)
            fmt_codes.append(fmt_index[spec.fmt["name"]])
            font_codes.append(font_index[spec.font_name])

        plate_rows.append(
            {
                "plate_id": pid,
                "split": ["train", "val", "test"][split],
                "format": spec.fmt["name"],
                "font": spec.font_name,
                "text": spec.text,
                "main_text": spec.main_text,
                "region": spec.region_text,
                "region_name": KZ_REGIONS_2012.get(spec.region_text)
                if spec.fmt["region_2012"]
                else KZ_REGIONS_PRE2012.get(spec.region_text, "Unknown"),
                "n_chars": len(spec.chars),
            }
        )

    if out_npz is None:
        out_npz = DATA_DIR / "cv_synth_chars.npz"
    if out_plates_csv is None:
        out_plates_csv = DATA_DIR / "cv_synth_plates.csv"

    np.savez_compressed(
        out_npz,
        X=np.stack(X).astype(np.uint8),
        y=np.array(y, dtype=np.int16),
        plate_id=np.array(plate_ids, dtype=np.int32),
        split=np.array(splits, dtype=np.uint8),
        position=np.array(positions, dtype=np.uint8),
        is_letter=np.array(is_letters, dtype=np.uint8),
        is_region=np.array(is_regions, dtype=np.uint8),
        fmt_code=np.array(fmt_codes, dtype=np.uint8),
        font_code=np.array(font_codes, dtype=np.uint8),
    )
    with open(out_plates_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(plate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(plate_rows)

    if sample_dir is not None:
        for i, (text, img) in enumerate(sample_imgs):
            img.save(sample_dir / f"sample_{i:02d}_{text.replace(' ', '_')}.png")

    return {
        "n_plates": n_plates,
        "n_crops": len(X),
        "split_counts": {s: int(np.sum(np.array(splits) == i)) for i, s in enumerate(["train", "val", "test"])},
        "plate_split_counts": {s: int(sum(1 for r in plate_rows if r["split"] == s)) for s in ["train", "val", "test"]},
        "format_counts": {k: int(sum(1 for r in plate_rows if r["format"] == k)) for k in fmt_index},
        "npz_path": str(out_npz),
        "plates_csv": str(out_plates_csv),
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.time()
    stats = generate_synthetic_char_dataset(
        n_plates=3600,
        seed=42,
        sample_dir=DATA_DIR / "synth_samples",
    )
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    print(json.dumps(stats, indent=2))
