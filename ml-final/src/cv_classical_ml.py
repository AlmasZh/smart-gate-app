"""Classical ML baselines for KZ license-plate character recognition.

Task: classify a 32x32 grayscale character crop into 36 classes
(0-9, A-Z).  Features: HOG descriptors (324 dims).
Models: Logistic Regression, Linear SVM, KNN, Random Forest.
The same train/test plate-level split is used for the neural network
experiments in ``cv_deep_learning.py``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import (
    ALPHABET,
    DATA_DIR,
    FIG_DIR,
    IDX_TO_CHAR,
    METRICS_DIR,
    NUM_CLASSES,
    PALETTE,
    TABLES_DIR,
    apply_plot_style,
    save_json,
    set_seed,
)
from cv_features import extract_hog_batch

MAX_TRAIN = 14000


def load_data():
    npz = np.load(DATA_DIR / "cv_synth_chars.npz")
    X, y, split = npz["X"], npz["y"].astype(np.int64), npz["split"]
    tr = np.where(split == 0)[0]
    te = np.where(split == 2)[0]
    rng = np.random.default_rng(42)
    if len(tr) > MAX_TRAIN:
        tr = rng.choice(tr, size=MAX_TRAIN, replace=False)
    print(f"Train crops: {len(tr)} (capped from full train) | Test crops: {len(te)}")
    return X, y, tr, te


def build_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=600, solver="lbfgs", random_state=42),
        ),
        "Linear SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.01, max_iter=3000, random_state=42),
        ),
        "KNN (k=5)": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
            min_samples_leaf=1,
        ),
    }


def score_predictions(model, X_test, y_test):
    pred = model.predict(X_test)
    out = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
    }
    # top-3 accuracy if scores are available
    try:
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)
        else:
            scores = model.decision_function(X_test)
        out["top3_accuracy"] = float(
            top_k_accuracy_score(y_test, scores, k=3, labels=np.arange(NUM_CLASSES))
        )
    except Exception:
        out["top3_accuracy"] = None
    return out, pred


def per_sample_latency_ms(model, X_sample):
    times = []
    for i in range(min(120, len(X_sample))):
        t0 = time.perf_counter()
        model.predict(X_sample[i : i + 1])
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main() -> None:
    apply_plot_style()
    set_seed(42)
    X, y, tr, te = load_data()

    print("Extracting HOG features...")
    t0 = time.perf_counter()
    F = extract_hog_batch(X)
    print(f"HOG shape: {F.shape} in {time.perf_counter()-t0:.1f}s")
    X_train, y_train = F[tr], y[tr]
    X_test, y_test = F[te], y[te]

    models = build_models()
    results = []
    preds = {}
    for name, clf in models.items():
        print(f"\nTraining {name}...")
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        scores, pred = score_predictions(clf, X_test, y_test)
        pred_time = time.perf_counter() - t1
        med_ms = per_sample_latency_ms(clf, X_test[:120])
        row = {
            "model": name,
            "features": "HOG 324",
            "train_samples": len(tr),
            "test_samples": len(te),
            "train_time_s": round(train_time, 2),
            "predict_test_s": round(pred_time, 3),
            "single_inference_ms": round(med_ms, 3),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in scores.items()},
        }
        results.append(row)
        preds[name] = pred
        print(f"  acc={scores['accuracy']:.4f} macroF1={scores['macro_f1']:.4f} train={train_time:.1f}s")

    res_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    res_df.to_csv(TABLES_DIR / "cv_classical_results.csv", index=False)
    print("\n", res_df.to_string(index=False))

    best_name = res_df.iloc[0]["model"]
    best_pred = preds[best_name]
    report = classification_report(
        y_test, best_pred, labels=np.arange(NUM_CLASSES), target_names=list(ALPHABET), output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "char": list(ALPHABET),
            "precision": [report[c]["precision"] for c in ALPHABET],
            "recall": [report[c]["recall"] for c in ALPHABET],
            "f1": [report[c]["f1-score"] for c in ALPHABET],
            "support": [report[c]["support"] for c in ALPHABET],
        }
    )
    per_class.to_csv(TABLES_DIR / "cv_classical_per_class_best.csv", index=False)

    cm = confusion_matrix(y_test, best_pred, labels=np.arange(NUM_CLASSES))
    cm_df = pd.DataFrame(cm, index=list(ALPHABET), columns=list(ALPHABET))
    cm_df.to_csv(TABLES_DIR / "cv_classical_confusion_best.csv")

    save_json(
        METRICS_DIR / "cv_classical_metrics.json",
        {
            "best_model": best_name,
            "max_train_samples": MAX_TRAIN,
            "results": results,
            "best_macro_precision": scores["macro_precision"],
            "best_macro_recall": scores["macro_recall"],
            "best_macro_f1": scores["macro_f1"],
            "best_per_class": per_class.to_dict(orient="records"),
        },
    )

    # ---------------- Plots --------------------------------------------
    # 1) model comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    order = res_df.sort_values("accuracy")
    colors = [PALETTE["primary"]] * len(order)
    best_idx = list(order["model"]).index(best_name)
    colors[best_idx] = PALETTE["accent"]
    ax = axes[0]
    y_pos = np.arange(len(order))
    ax.barh(y_pos - 0.18, order["accuracy"] * 100, height=0.36, color=colors, label="accuracy")
    ax.barh(y_pos + 0.18, order["macro_f1"] * 100, height=0.36, color="#94a3b8", label="macro F1")
    ax.set_yticks(y_pos, order["model"])
    ax.set_xlabel("Score (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Classical ML — character accuracy")
    ax.legend(fontsize=8, loc="lower right")
    for i, (_, r) in enumerate(order.iterrows()):
        ax.text(r["accuracy"] * 100 + 0.7, i - 0.18, f"{r['accuracy']*100:.1f}", va="center", fontsize=7.5)
    ax = axes[1]
    ax.barh(y_pos, order["train_time_s"], color="#7c3aed")
    ax.set_yticks(y_pos, order["model"])
    ax.set_xlabel("Training time (s)")
    ax.set_title("Training cost (12-core CPU, 14k samples)")
    for i, v in enumerate(order["train_time_s"]):
        ax.text(v + max(order["train_time_s"]) * 0.01, i, f"{v:.1f}s", va="center", fontsize=7.5)
    fig.suptitle("Classical ML baselines on HOG character features", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_DIR / "res_cv_ml_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2) confusion matrix
    fig, ax = plt.subplots(figsize=(11, 9.5))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(36), list(ALPHABET), fontsize=7.5)
    ax.set_yticks(range(36), list(ALPHABET), fontsize=7.5)
    for i in range(36):
        for j in range(36):
            if cm[i, j] and (i == j or cm[i, j] >= 8):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=5.2,
                        color="white" if cm_norm[i, j] > 0.55 else "black")
    ax.set_xlabel("Predicted character")
    ax.set_ylabel("True character")
    ax.set_title(f"Confusion matrix — best classical model: {best_name} (raw counts)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Row-normalized rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "res_cv_ml_confusion_best.png", bbox_inches="tight")
    plt.close(fig)

    # 3) per-class F1
    fig, ax = plt.subplots(figsize=(13, 4.4))
    cols = [PALETTE["secondary"] if c.isdigit() else PALETTE["primary"] for c in per_class["char"]]
    ax.bar(per_class["char"], per_class["f1"] * 100, color=cols)
    ax.set_ylim(0, 105)
    ax.set_ylabel("F1-score (%)")
    ax.set_xlabel("Class (digits = blue, letters = teal)")
    ax.set_title(f"Per-character F1 — {best_name}")
    worst = per_class.nsmallest(6, "f1")
    for _, r in worst.iterrows():
        ax.text(r["char"], r["f1"] * 100 + 1.2, f"{r['f1']*100:.0f}", ha="center", fontsize=7, color=PALETTE["danger"])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "res_cv_ml_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    # 4) misclassified examples
    wrong_idx = np.where(best_pred != y_test)[0]
    rng = np.random.default_rng(1)
    if len(wrong_idx) > 24:
        wrong_idx = rng.choice(wrong_idx, size=24, replace=False)
    n = len(wrong_idx)
    if n:
        cols_n = 6
        rows_n = int(np.ceil(n / cols_n))
        fig, axes = plt.subplots(rows_n, cols_n, figsize=(10.5, rows_n * 1.85))
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        Xte = X[te]
        for ax, wi in zip(axes.ravel(), wrong_idx):
            ax.imshow(Xte[wi], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"true: {IDX_TO_CHAR[y_test[wi]]}\npred: {IDX_TO_CHAR[best_pred[wi]]}", fontsize=8, color=PALETTE["danger"])
            ax.axis("off")
        fig.suptitle(f"Misclassified character crops — {best_name}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(FIG_DIR / "res_cv_ml_errors.png", bbox_inches="tight")
        plt.close(fig)

    print("Classical CV experiments done.")


if __name__ == "__main__":
    main()
