"""End-to-end evaluation of the trained CNN character reader on the 50 real KZ plate images.

Pipeline: plate crop localization (pretrained YOLOv9 ONNX detector if
``open-image-models`` is installed, otherwise OpenCV morphological candidates)
-> character segmentation -> trained CharCNN per character -> KZ grammar
constrained decoding (digit/letter positions) via KZPlateParser -> exact match
against ground truth.  Compared with the repository's existing EasyOCR baseline.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from common import (
    ALPHABET,
    BASELINE_RESULTS_JSON,
    DATA_DIR,
    FIG_DIR,
    METRICS_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    PALETTE,
    REAL_GROUND_TRUTH,
    REAL_IMAGES_DIR,
    REPO_ROOT,
    TABLES_DIR,
    apply_plot_style,
    save_json,
)
from cv_deep_learning import CharCNN

torch.set_num_threads(min(12, torch.get_num_threads() * 2))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CV_DIR = REPO_ROOT / "number-plate-cv-demo" / "smart_gate"
parser_mod = _load_module("kz_plate_parser_local", CV_DIR / "kz_plate_parser.py")
detector_mod = _load_module("plate_detector_local", CV_DIR / "plate_detector.py")
KZPlateParser = parser_mod.KZPlateParser
PlateDetector = detector_mod.PlateDetector
YOLOPlateDetector = getattr(detector_mod, "YOLOPlateDetector", None)


def clean_key(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r"[^A-Za-z0-9]", "", s).upper()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Candidate crops
# ---------------------------------------------------------------------------
_YOLO_CACHE: Dict[str, Any] = {"loaded": False, "detector": None}


def _get_yolo(yolo_already_warned: List[bool]):
    if _YOLO_CACHE["loaded"]:
        return _YOLO_CACHE["detector"]
    _YOLO_CACHE["loaded"] = True
    if YOLOPlateDetector is not None:
        try:
            _YOLO_CACHE["detector"] = YOLOPlateDetector(model_name="yolo-v9-s-608-license-plate-end2end", conf_thresh=0.25)
        except Exception as exc:
            if not yolo_already_warned[0]:
                print("YOLO detector unavailable:", exc)
                yolo_already_warned[0] = True
            _YOLO_CACHE["detector"] = None
    return _YOLO_CACHE["detector"]


def get_candidates(image_bgr: np.ndarray, yolo_already_warned: List[bool]) -> List[Tuple[np.ndarray, str, float]]:
    """Return list of (crop_bgr, source, conf)."""
    cands: List[Tuple[np.ndarray, str, float]] = []
    yolo = _get_yolo(yolo_already_warned)
    if yolo is not None:
        try:
            for crop, bbox, conf in yolo.detect_crops(image_bgr, max_candidates=3):
                cands.append((crop, "yolo", float(conf)))
        except Exception as exc:
            if not yolo_already_warned[0]:
                print("YOLO inference failed:", exc)
                yolo_already_warned[0] = True
    if not cands:
        det = PlateDetector(max_dimension=1280)
        try:
            for crop, bbox in det.extract_candidates(image_bgr)[:3]:
                # Skip tiny candidates
                if crop.size > 0:
                    cands.append((crop, "morphology", 0.5))
        except Exception:
            pass
    return cands


# ---------------------------------------------------------------------------
# Character segmentation
# ---------------------------------------------------------------------------
def _box_overlap(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / float(min(aw * ah, bw * bh) + 1e-6)


def segment_characters(crop_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Segment character-like boxes in a plate crop; returns (x, y, w, h) sorted by x."""
    h0, w0 = crop_bgr.shape[:2]
    if h0 < 24 or w0 < 48:
        return []
    # Normalize height to ~110 px for segmentation
    scale = 110.0 / h0
    img = cv2.resize(crop_bgr, (int(w0 * scale), 110), interpolation=cv2.INTER_CUBIC)
    H, W = img.shape[:2]

    # Detect and strip the blue KZ band on the left (if present)
    x_start = 0
    left = img[:, : max(1, int(W * 0.30))]
    b, g, r = left[:, :, 0].astype(int), left[:, :, 1].astype(int), left[:, :, 2].astype(int)
    blue_mask = (b > 70) & (b > r + 25) & (b > g + 5)
    col_blue = blue_mask.mean(axis=0)
    blue_cols = np.where(col_blue > 0.35)[0]
    if len(blue_cols) >= 3:
        x_start = int(blue_cols.max()) + 3
    img = img[:, x_start:]
    H, W = img.shape[:2]
    if W < 30:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    def filter_boxes(boxes, H, W):
        out = []
        for x, y, w, h in boxes:
            if h < 0.28 * H or h > 0.88 * H or w < 0.012 * W or w > 0.24 * W:
                continue
            ar = w / float(max(h, 1))
            if ar < 0.07 or ar > 1.35:
                continue
            if w * h < 0.0035 * W * H:
                continue
            if w > 0.60 * W:
                continue
            out.append((x, y, w, h))
        # keep boxes with height close to the dominant height
        if out:
            heights = np.array([b[3] for b in out])
            med = np.median(heights[heights >= np.percentile(heights, 30)])
            out = [b for b in out if 0.50 * med <= b[3] <= 1.60 * med]
        # remove heavily overlapping duplicates, keep larger area
        out = sorted(out, key=lambda b: b[2] * b[3], reverse=True)
        kept = []
        for b in out:
            if all(_box_overlap(b, k) < 0.45 for k in kept):
                kept.append(b)
        kept.sort(key=lambda b: b[0])
        return kept

    def boxes_from_binary(binary):
        binary = binary.copy()
        border = max(2, int(H * 0.035))
        binary[:border, :] = 0
        binary[H - border :, :] = 0
        binary[:, :2] = 0
        binary[:, W - 2 :] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        # RETR_LIST keeps characters inside a plate frame; the frame itself is
        # filtered out by the height/width rules.
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = filter_boxes([cv2.boundingRect(c) for c in contours], H, W)
        # Projection-profile fallback when contours are fragmented
        if len(boxes) < 5:
            proj = (binary > 0).sum(axis=0).astype(float)
            thresh = max(2.0, proj.max() * 0.10)
            active = proj >= thresh
            runs = []
            start = None
            for x, a in enumerate(active):
                if a and start is None:
                    start = x
                elif not a and start is not None:
                    if x - start >= 2:
                        runs.append((start, x))
                    start = None
            if start is not None:
                runs.append((start, len(active)))
            pboxes = []
            for x1, x2 in runs:
                sub = binary[:, x1:x2]
                rows = np.where((sub > 0).sum(axis=1) > 0)[0]
                if len(rows) < 5:
                    continue
                pboxes.append((x1, int(rows.min()), x2 - x1, int(rows.max()) - int(rows.min())))
            pboxes = filter_boxes(pboxes, H, W)
            if len(pboxes) > len(boxes):
                boxes = pboxes
        return boxes

    _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, bin_norm = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates = [boxes_from_binary(b) for b in (bin_inv, bin_norm)]
    # Normal KZ plates are dark text on white; light text on coloured diplomatic/
    # special plates needs the other polarity.  Pick the polarity giving a
    # plausible single-line character count (5-9 boxes); otherwise the longer one.
    boxes = max(candidates, key=lambda bl: (5 <= len(bl) <= 9, -abs(len(bl) - 7), len(bl), len(bl)))
    boxes = boxes[:10]
    # Scale back to crop coordinates so the crop function can work on original resolution
    inv = 1.0 / scale
    out = []
    for x, y, w, h in boxes:
        out.append((int((x + x_start) * inv), int(y * inv), int(w * inv), int(h * inv)))
    return out


def box_to_crop32(crop_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    x, y, w, h = box
    H, W = crop_bgr.shape[:2]
    pad_x = max(2, int(w * 0.12))
    pad_y = max(2, int(h * 0.08))
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(W, x + w + pad_x), min(H, y + h + pad_y)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    sub = crop_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if len(sub.shape) == 3 else sub.copy()
    # Decide whether ink is darker (usual black-on-white KZ plate) or brighter
    # (light characters on coloured diplomatic / special plates), then make ink dark.
    border_pix = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg = float(np.median(border_pix))
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = gray > t
    ink_is_bright = False
    if bright.any() and (~bright).any():
        bright_mean = float(gray[bright].mean())
        if bright_mean > bg + 15.0:
            ink_is_bright = True
    th = bright if ink_is_bright else (~bright)
    if ink_is_bright:
        gray = 255 - gray
    ys, xs = np.where(th)
    if len(xs) >= 10:
        tx1, tx2, ty1, ty2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if tx2 - tx1 >= 3 and ty2 - ty1 >= 6:
            gray = gray[ty1:ty2, tx1:tx2]
    gh, gw = gray.shape[:2]
    bg = int(np.clip(np.percentile(gray, 90), 190, 255))
    side = int(max(gh, gw) * 1.12) + 2
    canvas = np.full((side, side), bg, dtype=np.uint8)
    oy = (side - gh) // 2
    ox = (side - gw) // 2
    canvas[oy : oy + gh, ox : ox + gw] = gray
    canvas = cv2.resize(canvas, (32, 32), interpolation=cv2.INTER_AREA)
    return canvas


# ---------------------------------------------------------------------------
# CNN decoding with KZ grammar
# ---------------------------------------------------------------------------
FORMATS = {
    "standard_2012": "DDDLLLDD",
    "legal_entity_2012": "DDDLLDD",
    "pre2012_standard": "LDDDLLL",
    "pre2012_company": "LDDDLL",
}
DIGIT_IDX = np.arange(0, 10)
LETTER_IDX = np.arange(10, 36)


def decode_predictions(probs: List[np.ndarray]) -> Tuple[Optional[str], Optional[str], float, str]:
    """Return (plate_text, format_type, score, raw_string).

    Segmentation may yield 0-2 extra blobs (screw, frame, noise).  We therefore
    try all subsequences of boxes of the length required by each KZ format and
    keep the best grammar-constrained decoding.
    """
    import itertools

    n = len(probs)
    raw_all = "".join(ALPHABET[int(np.argmax(p))] for p in probs)
    best = (None, None, -1e9, raw_all)
    for fmt, pattern in FORMATS.items():
        L = len(pattern)
        if n < L or n - L > 2:
            continue
        for comb in itertools.combinations(range(n), L):
            chars = []
            logp = 0.0
            for idx, kind in zip(comb, pattern):
                p = probs[idx]
                allowed = DIGIT_IDX if kind == "D" else LETTER_IDX
                restricted = p[allowed]
                idx_in = int(np.argmax(restricted))
                cls = int(allowed[idx_in])
                chars.append(ALPHABET[cls])
                logp += float(np.log(max(restricted[idx_in], 1e-9)))
            text = "".join(chars)
            score = logp / max(L, 1)
            parsed = KZPlateParser.match_plate_string(text)
            if parsed is not None:
                score += 2.0 if parsed.get("is_valid") else 0.5
                if parsed.get("format_type") == fmt:
                    score += 0.35
                if score > best[2]:
                    best = (parsed["plate"], fmt, score, text)
    if best[0] is not None:
        return best[0], best[1], best[2], best[3]
    return None, None, -1e9, raw_all


def load_cnn():
    device = torch.device("cpu")
    model = CharCNN(NUM_CLASSES)
    state = torch.load(MODELS_DIR / "cv_char_cnn_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    npz = np.load(DATA_DIR / "cv_synth_chars.npz")
    X = npz["X"].astype(np.float32) / 255.0
    split = npz["split"]
    mean, std = float(X[split == 0].mean()), float(X[split == 0].std())
    return model, mean, std


def read_plate_cnn(model, mean: float, std: float, crop_bgr: np.ndarray):
    boxes = segment_characters(crop_bgr)
    if len(boxes) < 5:
        return None, None, -1e9, "", 0, boxes
    crops = []
    used_boxes = []
    for b in boxes:
        c = box_to_crop32(crop_bgr, b)
        if c is not None:
            crops.append(c)
            used_boxes.append(b)
    if len(crops) < 5:
        return None, None, -1e9, "", 0, used_boxes
    arr = (np.stack(crops).astype(np.float32) / 255.0 - mean) / max(std, 1e-6)
    with torch.no_grad():
        logits = model(torch.from_numpy(arr[:, None, :, :]))
        probs = torch.softmax(logits, dim=1).numpy()
    plate, fmt, score, raw = decode_predictions([p for p in probs])
    return plate, fmt, score, raw, len(crops), used_boxes


def main() -> None:
    apply_plot_style()
    model, mean, std = load_cnn()
    gt = json.loads(Path(REAL_GROUND_TRUTH).read_text(encoding="utf-8"))
    warned = [False]
    details = []
    t_total0 = time.perf_counter()
    for item in gt:
        filepath = REAL_IMAGES_DIR / item["filename"]
        image = cv2.imread(str(filepath))
        t0 = time.perf_counter()
        cands = get_candidates(image, warned)
        best = {"plate": None, "fmt": None, "score": -1e9, "source": None, "conf": 0.0, "n_chars": 0, "raw": ""}
        for crop, source, conf in cands:
            plate, fmt, score, raw, nchars, boxes = read_plate_cnn(model, mean, std, crop)
            if plate is not None and score > best["score"]:
                best = {"plate": plate, "fmt": fmt, "score": score, "source": source,
                        "conf": conf, "n_chars": nchars, "raw": raw}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gt_key = clean_key(item["plate"])
        pred_key = clean_key(best["plate"]) if best["plate"] else ""
        if not pred_key:
            status = "FAIL"
        elif pred_key == gt_key:
            status = "PASS"
        elif (len(pred_key) >= 4 and pred_key in gt_key) or (len(gt_key) >= 4 and gt_key in pred_key):
            status = "PARTIAL"
        else:
            status = "DIFF"
        cer = levenshtein(pred_key, gt_key) / max(len(gt_key), 1)
        details.append({
            "id": item["id"], "filename": item["filename"], "ground_truth": item["plate"],
            "category": item.get("category"), "detected_plate": best["plate"] or "NOT_FOUND",
            "raw_chars": best["raw"], "format": best["fmt"], "n_chars": best["n_chars"],
            "source": best["source"], "candidate_conf": round(best["conf"], 3),
            "match_status": status, "cer": round(float(cer), 3),
            "processing_time_ms": round(elapsed_ms, 1),
        })
    total = len(details)
    df = pd.DataFrame(details)
    df.to_csv(TABLES_DIR / "cv_real_eval_details.csv", index=False)

    detected = int((df["match_status"] != "FAIL").sum())
    exact = int((df["match_status"] == "PASS").sum())
    partial = int((df["match_status"] == "PARTIAL").sum())
    avg_cer = float(df["cer"].mean())
    avg_time = float(df["processing_time_ms"].mean())
    metrics = {
        "n_images": total,
        "detected_count": detected,
        "detection_rate_pct": round(100 * detected / total, 1),
        "exact_matches": exact,
        "exact_match_pct": round(100 * exact / total, 1),
        "partial_matches": partial,
        "effective_matches": exact + partial,
        "effective_accuracy_pct": round(100 * (exact + partial) / total, 1),
        "avg_cer": round(avg_cer, 4),
        "avg_latency_ms": round(avg_time, 1),
        "total_eval_time_s": round(time.perf_counter() - t_total0, 1),
        "yolo_available": bool(warned[0] is False and YOLOPlateDetector is not None),
        "baseline_metrics": json.loads(Path(BASELINE_RESULTS_JSON).read_text(encoding="utf-8"))["metrics"],
        "by_category": {
            cat: {"n": int(len(g)), "exact": int((g["match_status"] == "PASS").sum()), "detected": int((g["match_status"] != "FAIL").sum())}
            for cat, g in df.groupby("category")
        },
    }
    save_json(METRICS_DIR / "cv_real_eval_metrics.json", metrics)

    # comparison figure
    base = metrics["baseline_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    labels = ["Detection rate", "Exact match", "Exact + partial"]
    baseline_vals = [base["detection_rate_pct"], base["pass_rate_pct"], base["effective_accuracy_pct"]]
    ours = [metrics["detection_rate_pct"], metrics["exact_match_pct"], metrics["effective_accuracy_pct"]]
    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x - 0.19, baseline_vals, width=0.38, color="#94a3b8", label="Existing EasyOCR pipeline")
    ax.bar(x + 0.19, ours, width=0.38, color=PALETTE["primary"], label="Our CNN + grammar reader")
    for i, (a, b) in enumerate(zip(baseline_vals, ours)):
        ax.text(i - 0.19, a + 1, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.19, b + 1, f"{b:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of 50 real images")
    ax.set_title("Real-image end-to-end accuracy")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    ax.hist(df["cer"].clip(0, 1), bins=20, color=PALETTE["accent"])
    ax.set_xlabel("Character error rate (CER) per image")
    ax.set_ylabel("Images")
    ax.set_title(f"CER distribution (mean = {avg_cer:.3f})")
    fig.suptitle("End-to-end CNN evaluation on the 50 real Kazakhstani plate images", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_DIR / "res_cv_real_eval.png", bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({k: v for k, v in metrics.items() if k not in ("by_category", "baseline_metrics")}, indent=2))


if __name__ == "__main__":
    main()
