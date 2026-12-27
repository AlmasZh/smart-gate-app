"""Shared paths, constants and plotting helpers for the ML Final remake."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
REAL_DATASET_DIR = REPO_ROOT / "number-plate-cv-demo" / "dataset"
REAL_IMAGES_DIR = REAL_DATASET_DIR / "images"
REAL_GROUND_TRUTH = REAL_DATASET_DIR / "ground_truth.json"
BASELINE_RESULTS_JSON = REPO_ROOT / "number-plate-cv-demo" / "test_results.json"

DATA_DIR = ML_ROOT / "data"
OUT_DIR = ML_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
METRICS_DIR = OUT_DIR / "metrics"
TABLES_DIR = OUT_DIR / "tables"
MODELS_DIR = OUT_DIR / "models"
DOCS_DIR = ML_ROOT / "docs"
FONTS_DIR = ML_ROOT / "fonts"

for _p in (DATA_DIR, FIG_DIR, METRICS_DIR, TABLES_DIR, MODELS_DIR, DOCS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALPHABET = DIGITS + LETTERS
CHAR_TO_IDX = {c: i for i, c in enumerate(ALPHABET)}
IDX_TO_CHAR = {i: c for c, i in CHAR_TO_IDX.items()}
NUM_CLASSES = len(ALPHABET)

# Kazakh plate grammar used by the app (smart_gate/kz_plate_parser.py)
KZ_REGIONS_2012: Dict[str, str] = {
    "01": "Astana",
    "02": "Almaty",
    "03": "Akmola Region",
    "04": "Aktobe Region",
    "05": "Almaty Region",
    "06": "Atyrau Region",
    "07": "West Kazakhstan Region",
    "08": "Zhambyl Region",
    "09": "Karaganda Region",
    "10": "Kostanay Region",
    "11": "Kyzylorda Region",
    "12": "Mangystau Region",
    "13": "Turkestan Region",
    "14": "Pavlodar Region",
    "15": "North Kazakhstan Region",
    "16": "East Kazakhstan Region",
    "17": "Shymkent",
    "18": "Abai Region",
    "19": "Zhetysu Region",
    "20": "Ulytau Region",
}
KZ_REGIONS_PRE2012 = {
    "A": "Almaty city",
    "B": "Almaty Region",
    "C": "Akmola Region",
    "D": "Aktobe Region",
    "E": "Atyrau Region",
    "F": "East Kazakhstan Region",
    "H": "Zhambyl Region",
    "M": "Karaganda Region",
    "N": "Kyzylorda Region",
    "P": "North Kazakhstan Region",
    "R": "Mangystau Region",
    "S": "Pavlodar Region",
    "X": "South Kazakhstan / Turkestan",
    "Z": "Astana city",
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 170,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
        }
    )


PALETTE = {
    "primary": "#0f766e",
    "secondary": "#2563eb",
    "accent": "#d97706",
    "danger": "#dc2626",
    "success": "#16a34a",
    "muted": "#64748b",
    "purple": "#7c3aed",
    "pink": "#db2777",
    "cyan": "#0891b2",
}
