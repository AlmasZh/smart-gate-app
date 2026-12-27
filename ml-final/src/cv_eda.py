"""Exploratory Data Analysis for the Computer Vision (Kazakhstan plate) dataset."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import (
    ALPHABET,
    BASELINE_RESULTS_JSON,
    CHAR_TO_IDX,
    DATA_DIR,
    DIGITS,
    FIG_DIR,
    IDX_TO_CHAR,
    LETTERS,
    METRICS_DIR,
    REAL_GROUND_TRUTH,
    REAL_IMAGES_DIR,
    TABLES_DIR,
    PALETTE,
    apply_plot_style,
    save_json,
)
from cv_features import extract_hog

CATEGORY_GROUPS = {
    "standard_2012": "Modern standard",
    "standard_two_line": "Modern standard",
    "legal_entity": "Modern standard",
    "legal_entity_two_line": "Modern standard",
    "pre2012_standard": "Pre-2012",
    "pre2012_company": "Pre-2012",
    "pre2012_square": "Pre-2012",
    "diplomatic": "Special / foreign",
    "foreign_resident": "Special / foreign",
    "foreign_company": "Special / foreign",
    "non_resident": "Special / foreign",
    "non_resident_two_line": "Special / foreign",
    "police": "Special / foreign",
    "defense": "Special / foreign",
    "special": "Special / foreign",
    "special_ast": "Special / foreign",
    "trailer": "Trailer / transit",
    "motorcycle": "Trailer / transit",
    "transit": "Trailer / transit",
    "transit_series": "Trailer / transit",
    "street_vehicle": "Street scene",
}


def compute_image_features() -> pd.DataFrame:
    gt = json.loads(Path(REAL_GROUND_TRUTH).read_text(encoding="utf-8"))
    rows = []
    for item in gt:
        p = REAL_IMAGES_DIR / item["filename"]
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edges = cv2.Canny(gray, 80, 160)
        edge_density = float((edges > 0).mean())
        b, g, r = cv2.split(img.astype(np.float32))
        colorfulness = float(np.sqrt(b.std() ** 2 + g.std() ** 2 + r.std() ** 2))
        plate = item.get("plate", "")
        plate_clean = "".join(ch for ch in plate.upper() if ch.isalnum())
        rows.append(
            {
                "id": item["id"],
                "filename": item["filename"],
                "plate": plate,
                "category": item.get("category", "unknown"),
                "category_group": CATEGORY_GROUPS.get(item.get("category"), "Other"),
                "is_street": item.get("type") == "street_scene",
                "width": w,
                "height": h,
                "megapixels": round(w * h / 1e6, 3),
                "aspect_ratio": round(w / max(h, 1), 3),
                "file_kb": round(p.stat().st_size / 1024.0, 1),
                "brightness": round(brightness, 2),
                "contrast": round(contrast, 2),
                "sharpness": round(sharpness, 2),
                "edge_density": round(edge_density, 4),
                "colorfulness": round(colorfulness, 2),
                "plate_length": len(plate_clean),
                "n_digits": sum(c.isdigit() for c in plate_clean),
                "n_letters": sum(c.isalpha() for c in plate_clean),
                "region_code": item.get("category"),
            }
        )
    df = pd.DataFrame(rows)
    baseline = json.loads(Path(BASELINE_RESULTS_JSON).read_text(encoding="utf-8"))
    bdet = pd.DataFrame(baseline["details"])[
        ["id", "match_status", "detected_plate", "confidence", "processing_time_ms", "gate_status"]
    ]
    df = df.merge(bdet, on="id", how="left")
    df["exact_match"] = (df["match_status"] == "PASS").astype(int)
    df["effective_match"] = df["match_status"].isin(["PASS", "PARTIAL"]).astype(int)
    df["detected"] = (df["detected_plate"] != "NOT_FOUND").astype(int)
    return df


def plot_real_samples(df: pd.DataFrame) -> None:
    ids = [26, 30, 9, 15, 28, 32, 34, 44, 2, 5, 22, 45, 46, 47, 48, 50]
    sub = df[df["id"].isin(ids)].sort_values("id", key=lambda s: s.map({i: k for k, i in enumerate(ids)}))
    fig, axes = plt.subplots(4, 4, figsize=(13, 9))
    for ax, (_, row) in zip(axes.ravel(), sub.iterrows()):
        img = cv2.imread(str(REAL_IMAGES_DIR / row["filename"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        mark = {"PASS": "✓", "PARTIAL": "~", "DIFF": "✗", "FAIL": "✗"}.get(row["match_status"], "?")
        color = {"PASS": "#16a34a", "PARTIAL": "#d97706"}.get(row["match_status"], "#dc2626")
        ax.set_title(f"#{int(row['id'])}  GT: {row['plate']}\n{row['category']} · baseline {row['match_status']} {mark}",
                     fontsize=8.5, color=color, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(2)
    fig.suptitle("Real Kazakhstani plate dataset — representative examples (44 close-ups + 6 street scenes)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "eda_cv_real_samples.png", bbox_inches="tight")
    plt.close(fig)


def plot_category_distribution(df: pd.DataFrame) -> None:
    counts = df["category"].value_counts().sort_values()
    groups = [CATEGORY_GROUPS.get(c, "Other") for c in counts.index]
    group_colors = {
        "Modern standard": "#0f766e",
        "Pre-2012": "#2563eb",
        "Special / foreign": "#7c3aed",
        "Trailer / transit": "#d97706",
        "Street scene": "#dc2626",
        "Other": "#64748b",
    }
    colors = [group_colors[g] for g in groups]
    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(counts.index, counts.values, color=colors, edgecolor="white")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_width() + 0.08, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9)
    ax.set_xlabel("Number of images")
    ax.set_title("Plate category distribution (n = 50 real images)")
    handles = [Patch(facecolor=c, label=g) for g, c in group_colors.items() if g in groups]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    ax.set_xlim(0, counts.max() + 1.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_cv_category_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_image_properties(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    is_street = df["is_street"].astype(bool)
    # Resolution scatter
    ax = axes[0, 0]
    ax.scatter(df.loc[~is_street, "width"], df.loc[~is_street, "height"], s=55, alpha=0.85,
               color=PALETTE["primary"], label="plate close-up")
    ax.scatter(df.loc[is_street, "width"], df.loc[is_street, "height"], s=75, marker="^",
               color=PALETTE["danger"], label="street scene")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Image width (px, log)")
    ax.set_ylabel("Image height (px, log)")
    ax.set_title("Resolution spread (80×23 up to 4000×3000)")
    ax.legend(fontsize=8)
    top = df.nlargest(3, "width")
    for _, r in top.iterrows():
        ax.annotate(f"#{int(r['id'])}", (r["width"], r["height"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    # Aspect ratio
    ax = axes[0, 1]
    ax.hist(df.loc[~is_street, "aspect_ratio"], bins=18, color=PALETTE["primary"], alpha=0.75, label="plate close-up")
    ax.hist(df.loc[is_street, "aspect_ratio"], bins=10, color=PALETTE["danger"], alpha=0.65, label="street scene")
    ax.axvline(df["aspect_ratio"].median(), color="black", ls="--", lw=1, label=f"median {df['aspect_ratio'].median():.2f}")
    ax.set_xlabel("Aspect ratio (w / h)")
    ax.set_ylabel("Images")
    ax.set_title("Aspect ratio distribution")
    ax.legend(fontsize=8)
    # Brightness
    ax = axes[1, 0]
    ax.hist(df["brightness"], bins=18, color=PALETTE["secondary"], alpha=0.8)
    ax.axvline(df["brightness"].mean(), color="black", ls="--", lw=1, label=f"mean {df['brightness'].mean():.1f}")
    ax.set_xlabel("Mean grayscale brightness (0–255)")
    ax.set_ylabel("Images")
    ax.set_title("Brightness distribution")
    ax.legend(fontsize=8)
    # Sharpness
    ax = axes[1, 1]
    ax.hist(np.log10(df["sharpness"].clip(lower=1e-3)), bins=18, color=PALETTE["accent"], alpha=0.85)
    ax.set_xlabel("log10(Laplacian variance + ε)  →  blurrier ←")
    ax.set_ylabel("Images")
    ax.set_title("Sharpness distribution")
    ax.text(0.02, 0.95, f"median sharpness = {df['sharpness'].median():.1f}\nrange = {df['sharpness'].min():.1f} … {df['sharpness'].max():.0f}",
            transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round", fc="#f8fafc", ec="#cbd5e1"))
    fig.suptitle("Image-level features of the real dataset", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "eda_cv_image_properties.png", bbox_inches="tight")
    plt.close(fig)


def plot_plate_structure(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    # Plate length
    ax = axes[0, 0]
    vc = df["plate_length"].value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=PALETTE["primary"])
    for x, y in zip(vc.index, vc.values):
        ax.text(x, y + 0.25, str(y), ha="center", fontsize=9)
    ax.set_xlabel("Characters in normalized plate (spaces removed)")
    ax.set_ylabel("Images")
    ax.set_title("Plate string length")
    # Character frequency
    ax = axes[0, 1]
    counts = Counter()
    digit_counts = Counter()
    letter_counts = Counter()
    for s in df["plate"]:
        for ch in s.upper():
            if ch.isalnum():
                counts[ch] += 1
                (digit_counts if ch.isdigit() else letter_counts)[ch] += 1
    chars = [c for c in ALPHABET if counts.get(c, 0) > 0]
    vals = [counts[c] for c in chars]
    cols = [PALETTE["secondary"] if c.isdigit() else PALETTE["primary"] for c in chars]
    ax.bar(chars, vals, color=cols)
    ax.set_xlabel("Character (digits = blue, letters = teal)")
    ax.set_ylabel("Occurrences")
    ax.set_title("Character frequency across real ground-truth plates")
    ax.tick_params(axis="x", labelsize=7)
    # Region codes/letters
    ax = axes[1, 0]
    regions = Counter()
    for s in df["plate"]:
        parts = s.split()
        if len(parts) == 3 and parts[-1].isdigit():
            regions[parts[-1]] += 1
        elif len(parts) == 3 and parts[0].isalpha():
            regions[parts[0]] += 1
    rc = regions.most_common(15)
    ax.barh([k for k, _ in rc][::-1], [v for _, v in rc][::-1], color=PALETTE["purple"])
    ax.set_xlabel("Images")
    ax.set_title("Most frequent region codes (2012) / prefixes (pre-2012)")
    # Group vs baseline exact rate
    ax = axes[1, 1]
    grp = df.groupby("category_group").agg(n=("id", "count"), exact=("exact_match", "mean"), effective=("effective_match", "mean")).sort_values("exact")
    y = np.arange(len(grp))
    ax.barh(y - 0.18, grp["exact"] * 100, height=0.36, color=PALETTE["primary"], label="exact match")
    ax.barh(y + 0.18, grp["effective"] * 100, height=0.36, color=PALETTE["accent"], label="exact + partial")
    ax.set_yticks(y, [f"{i} (n={int(n)})" for i, n in zip(grp.index, grp["n"])])
    ax.set_xlabel("Rate on baseline EasyOCR pipeline (%)")
    ax.set_title("Baseline recognition rate by plate family")
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Plate structure, characters and baseline difficulty", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "eda_cv_plate_structure.png", bbox_inches="tight")
    plt.close(fig)


def plot_baseline_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    # Match status counts
    ax = axes[0, 0]
    order = ["PASS", "PARTIAL", "DIFF", "FAIL"]
    counts = df["match_status"].value_counts().reindex(order).fillna(0).astype(int)
    colors = ["#16a34a", "#d97706", "#ea580c", "#dc2626"]
    bars = ax.bar(order, counts.values, color=colors)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v} ({v/len(df)*100:.0f}%)", ha="center", fontsize=9)
    ax.set_ylabel("Images")
    ax.set_title("Baseline EasyOCR pipeline outcomes (n=50)")
    # Latency distribution
    ax = axes[0, 1]
    data = [df.loc[df["match_status"] == s, "processing_time_ms"].dropna().values for s in order]
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c + "66")
        patch.set_edgecolor(c)
    ax.set_ylabel("Inference latency (ms, CPU)")
    ax.set_title("Latency by recognition outcome")
    for i, vals in enumerate(data, start=1):
        if len(vals):
            ax.text(i, np.median(vals) + 60, f"med {np.median(vals):.0f}", ha="center", fontsize=7.5)
    # Sharpness vs success
    ax = axes[1, 0]
    groups = [df.loc[df["exact_match"] == 1, "sharpness"].values, df.loc[df["exact_match"] == 0, "sharpness"].values]
    bp = ax.boxplot(groups, tick_labels=["exact match", "not exact"], patch_artist=True)
    bp["boxes"][0].set_facecolor("#16a34a55")
    bp["boxes"][1].set_facecolor("#dc262655")
    ax.set_yscale("log")
    ax.set_ylabel("Laplacian variance (log)")
    ax.set_title("Image sharpness vs baseline exact match")
    for i, vals in enumerate(groups, start=1):
        ax.text(i, np.median(vals) * 1.25, f"med {np.median(vals):.0f}", ha="center", fontsize=8)
    # Correlation of image features with exact match
    ax = axes[1, 1]
    feats = ["width", "height", "megapixels", "aspect_ratio", "file_kb", "brightness", "contrast", "sharpness", "edge_density", "colorfulness"]
    corrs = []
    for f in feats:
        c = df[[f, "exact_match"]].corr().iloc[0, 1]
        corrs.append(c)
    order_idx = np.argsort(corrs)
    vals = np.array(corrs)[order_idx]
    names = np.array(feats)[order_idx]
    cols = [PALETTE["success"] if v > 0 else PALETTE["danger"] for v in vals]
    ax.barh(names, vals, color=cols)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Point-biserial correlation with exact match (r)")
    ax.set_title("Which image properties correlate with success?")
    for i, v in enumerate(vals):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.set_xlim(-0.45, 0.45)
    fig.suptitle("Existing CV baseline (50 real images) — error analysis", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "eda_cv_baseline_analysis.png", bbox_inches="tight")
    plt.close(fig)


def plot_synthetic_eda() -> Dict:
    npz = np.load(DATA_DIR / "cv_synth_chars.npz")
    X, y, split = npz["X"], npz["y"], npz["split"]
    plates = pd.read_csv(DATA_DIR / "cv_synth_plates.csv")
    sample_dir = DATA_DIR / "synth_samples"
    sample_files = sorted(sample_dir.glob("*.png")) if sample_dir.exists() else []

    # 1) sample grid
    if sample_files:
        n = min(16, len(sample_files))
        cols = 2
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(13, rows * 1.65))
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, p in zip(axes.ravel(), sample_files[:n]):
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_title(p.stem.split("_", 2)[-1].replace("_", " "), fontsize=9, fontweight="bold")
            ax.axis("off")
        fig.suptitle("Synthetic Kazakhstani plates generated for ML/DL training", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(FIG_DIR / "eda_cv_synthetic_samples.png", bbox_inches="tight")
        plt.close(fig)

    # 2) distributions
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    vc = plates["format"].value_counts()
    ax.bar(vc.index, vc.values, color=PALETTE["primary"])
    ax.set_title("Synthetic plates by format")
    ax.set_ylabel("Plates")
    ax.tick_params(axis="x", rotation=15, labelsize=8)
    for i, v in enumerate(vc.values):
        ax.text(i, v + 15, str(v), ha="center", fontsize=8)
    ax = axes[0, 1]
    sc = pd.Series(split).map({0: "train (70%)", 1: "val (15%)", 2: "test (15%)"}).value_counts()
    ax.bar(sc.index, sc.values, color=[PALETTE["primary"], PALETTE["accent"], PALETTE["purple"]])
    ax.set_title("Character crops by split (no plate leakage)")
    ax.set_ylabel("Character crops")
    for i, v in enumerate(sc.values):
        ax.text(i, v + 100, str(v), ha="center", fontsize=8)
    ax = axes[1, 0]
    counts = np.bincount(y, minlength=36)
    cols = [PALETTE["secondary"] if i < 10 else PALETTE["primary"] for i in range(36)]
    ax.bar(list(ALPHABET), counts, color=cols)
    ax.set_title("Character class balance (36 classes)")
    ax.set_ylabel("Crops")
    ax.tick_params(axis="x", labelsize=7)
    ax = axes[1, 1]
    # intensity distribution digits vs letters
    digit_means = X[y < 10].mean(axis=(1, 2))
    letter_means = X[y >= 10].mean(axis=(1, 2))
    ax.hist(digit_means, bins=40, alpha=0.6, label="digits", color=PALETTE["secondary"], density=True)
    ax.hist(letter_means, bins=40, alpha=0.6, label="letters", color=PALETTE["primary"], density=True)
    ax.set_title("Mean pixel intensity of generated crops")
    ax.set_xlabel("Mean grayscale value")
    ax.legend(fontsize=8)
    fig.suptitle("Synthetic dataset overview (n = 3,600 plates, ~26k character crops)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "eda_cv_synthetic_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 3) one example crop per class
    fig, axes = plt.subplots(6, 6, figsize=(8.5, 9))
    rng = np.random.default_rng(7)
    for cls in range(36):
        idxs = np.where((y == cls) & (split == 2))[0]
        ax = axes.ravel()[cls]
        if len(idxs):
            ax.imshow(X[rng.choice(idxs)], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{IDX_TO_CHAR[cls]}", fontsize=9, fontweight="bold", pad=1.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("32×32 synthetic character crops (one test example per class)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "eda_cv_char_crops.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "n_plates": int(len(plates)),
        "n_crops": int(len(y)),
        "format_counts": {k: int(v) for k, v in plates["format"].value_counts().items()},
        "split_crop_counts": {str(k): int(v) for k, v in pd.Series(split).value_counts().sort_index().items()},
        "class_counts_min_max": [int(counts.min()), int(counts.max())],
        "crop_intensity_mean_std": [round(float(X.mean()), 2), round(float(X.std()), 2)],
    }


def plot_hog_features() -> None:
    npz = np.load(DATA_DIR / "cv_synth_chars.npz")
    X, y, split = npz["X"], npz["y"], npz["split"]
    classes = ["A", "B", "8", "0", "5", "S", "K", "Z"]
    fig, axes = plt.subplots(2, len(classes), figsize=(14, 4.0))
    for col, ch in enumerate(classes):
        cls = CHAR_TO_IDX[ch]
        idx = np.where((y == cls) & (split == 0))[0][0]
        crop = X[idx]
        axes[0, col].imshow(crop, cmap="gray")
        axes[0, col].set_title(f"'{ch}' crop", fontsize=9)
        axes[0, col].axis("off")
        # manual HOG arrow plot
        ax = axes[1, col]
        ax.imshow(crop, cmap="gray", alpha=0.35)
        gx = cv2.Sobel(crop.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang = ang % 180
        nbins = 9
        cell = 8
        for cy in range(0, 32, cell):
            for cx in range(0, 32, cell):
                m = mag[cy : cy + cell, cx : cx + cell]
                a = ang[cy : cy + cell, cx : cx + cell]
                hist, _ = np.histogram(a, bins=nbins, range=(0, 180), weights=m)
                hist = hist / (hist.max() + 1e-6)
                ox, oy = cx + cell / 2, cy + cell / 2
                for b in range(nbins):
                    if hist[b] < 0.2:
                        continue
                    theta = np.deg2rad((b + 0.5) * 180 / nbins)
                    dx = np.cos(theta) * 4.5 * hist[b]
                    dy = -np.sin(theta) * 4.5 * hist[b]
                    ax.plot([ox - dx, ox + dx], [oy - dy, oy + dy], color="#f97316", lw=1.6)
        ax.set_xlim(0, 32)
        ax.set_ylim(32, 0)
        ax.axis("off")
        ax.set_title("HOG (9 bins, 8×8 cells)", fontsize=7.5)
    fig.suptitle("Hand-crafted features used by classical ML: HOG gradient orientation per cell", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_DIR / "eda_cv_hog_features.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    apply_plot_style()
    df = compute_image_features()
    df.to_csv(TABLES_DIR / "cv_real_image_features.csv", index=False)
    plot_real_samples(df)
    plot_category_distribution(df)
    plot_image_properties(df)
    plot_plate_structure(df)
    plot_baseline_analysis(df)
    synth_stats = plot_synthetic_eda()
    plot_hog_features()

    numeric = ["width", "height", "megapixels", "aspect_ratio", "file_kb", "brightness", "contrast", "sharpness", "edge_density", "colorfulness"]
    corr_exact = {f: round(float(df[[f, "exact_match"]].corr().iloc[0, 1]), 3) for f in numeric}
    corr_eff = {f: round(float(df[[f, "effective_match"]].corr().iloc[0, 1]), 3) for f in numeric}
    base = json.loads(Path(BASELINE_RESULTS_JSON).read_text(encoding="utf-8"))
    stats = {
        "real_dataset": {
            "n_images": int(len(df)),
            "street_scenes": int(df["is_street"].sum()),
            "categories": int(df["category"].nunique()),
            "category_counts": {k: int(v) for k, v in df["category"].value_counts().items()},
            "image_stats": {
                col: {
                    "min": float(df[col].min()),
                    "median": float(df[col].median()),
                    "mean": round(float(df[col].mean()), 2),
                    "max": float(df[col].max()),
                    "std": round(float(df[col].std()), 2),
                }
                for col in numeric
            },
            "plate_char_frequency": {k: int(v) for k, v in Counter(ch for s in df["plate"] for ch in s.upper() if ch.isalnum()).most_common()},
            "correlation_with_exact_match": corr_exact,
            "correlation_with_effective_match": corr_eff,
            "baseline_metrics": base["metrics"],
            "baseline_outcomes": {k: int(v) for k, v in df["match_status"].value_counts().items()},
            "baseline_exact_rate_by_group": {
                k: {"n": int(v["n"]), "exact_rate": round(float(v["exact"]), 3), "effective_rate": round(float(v["effective"]), 3)}
                for k, v in df.groupby("category_group").agg(n=("id", "count"), exact=("exact_match", "mean"), effective=("effective_match", "mean")).iterrows()
            },
            "baseline_confidence_stats": {
                "mean_detected": round(float(df.loc[df["detected"] == 1, "confidence"].mean()), 3),
                "mean_exact": round(float(df.loc[df["exact_match"] == 1, "confidence"].mean()), 3) if df["exact_match"].any() else None,
                "mean_wrong": round(float(df.loc[(df["detected"] == 1) & (df["exact_match"] == 0), "confidence"].mean()), 3),
            },
        },
        "synthetic_dataset": synth_stats,
    }
    save_json(METRICS_DIR / "cv_eda_stats.json", stats)
    print(json.dumps(stats["real_dataset"]["correlation_with_exact_match"], indent=2))
    print("EDA CV complete. Figures in", FIG_DIR)


if __name__ == "__main__":
    main()
