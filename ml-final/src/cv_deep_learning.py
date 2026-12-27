"""Deep learning experiments for KZ plate character recognition (PyTorch, CPU).

1. Optimizer x learning-rate grid for a compact CNN:
   optimizers = {Adam, SGD(momentum=0.9), RMSprop}
   learning rates = {1e-1, 1e-2, 1e-3, 1e-4}
2. Architecture comparison: MLP vs CNN (same best optimizer/LR).
3. Final CNN trained on the full synthetic training split; evaluation on the
   held-out test split with per-class metrics, confusion matrix and errors.
4. Combined comparison with classical ML baselines.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from common import (
    ALPHABET,
    DATA_DIR,
    FIG_DIR,
    IDX_TO_CHAR,
    METRICS_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    PALETTE,
    TABLES_DIR,
    apply_plot_style,
    save_json,
    set_seed,
)

torch.set_num_threads(min(12, os.cpu_count() or 4))
DEVICE = torch.device("cpu")


class CharCNN(nn.Module):
    """Compact CPU-friendly CNN: 3 conv+BN+pool blocks (16-32-64) + FC 128."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CharMLP(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def load_tensors():
    npz = np.load(DATA_DIR / "cv_synth_chars.npz")
    X, y, split = npz["X"], npz["y"].astype(np.int64), npz["split"]
    Xf = X.astype(np.float32) / 255.0
    tr_mean, tr_std = float(Xf[split == 0].mean()), float(Xf[split == 0].std())
    Xf = (Xf - tr_mean) / max(tr_std, 1e-6)
    Xt = torch.from_numpy(Xf[:, None, :, :])
    yt = torch.from_numpy(y)
    idx = {name: torch.from_numpy(np.where(split == code)[0].astype(np.int64)) for code, name in enumerate(["train", "val", "test"])}
    return Xt, yt, idx


def make_optimizer(model: nn.Module, opt_name: str, lr: float) -> torch.optim.Optimizer:
    if opt_name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if opt_name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
    if opt_name == "RMSprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr)
    raise ValueError(opt_name)


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, batch_size: int = 512) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    preds = []
    ys = []
    criterion = nn.CrossEntropyLoss()
    for start in range(0, len(idx), batch_size):
        b = idx[start : start + batch_size]
        xb, yb = X[b], y[b]
        logits = model(xb)
        losses.append(float(criterion(logits, yb).item()) * len(b))
        preds.append(logits.argmax(1).cpu().numpy())
        ys.append(yb.numpy())
    pred = np.concatenate(preds)
    y_true = np.concatenate(ys)
    return float(np.mean(pred == y_true)), float(sum(losses) / len(idx)), pred, y_true


def train_model(
    arch: str,
    X: torch.Tensor,
    y: torch.Tensor,
    idx: Dict[str, torch.Tensor],
    opt_name: str,
    lr: float,
    epochs: int,
    train_subset: int | None = None,
    seed: int = 42,
    verbose: bool = False,
) -> Dict:
    set_seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)

    tr_idx = idx["train"]
    if train_subset is not None and len(tr_idx) > train_subset:
        perm = torch.randperm(len(tr_idx), generator=g)[:train_subset]
        tr_idx = tr_idx[perm]

    train_ds = TensorDataset(X[tr_idx], y[tr_idx])
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, generator=g, drop_last=False)

    model = CharCNN() if arch == "CNN" else CharMLP()
    if arch == "CNN":
        model = model.to(DEVICE)
    optimizer = make_optimizer(model, opt_name, lr)
    criterion = nn.CrossEntropyLoss()

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    t0 = time.perf_counter()
    diverged = False

    val_idx = idx["val"]
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_n = 0
        ep_t0 = time.perf_counter()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            total_correct += int((logits.argmax(1) == yb).sum().item())
            total_n += len(yb)
        if diverged:
            history["epoch"].append(ep)
            history["train_loss"].append(float("nan"))
            history["train_acc"].append(float("nan"))
            history["val_loss"].append(float("nan"))
            history["val_acc"].append(float("nan"))
            break
        train_loss = total_loss / total_n
        train_acc = total_correct / total_n
        val_acc, val_loss, _, _ = evaluate(model, X, y, val_idx)
        history["epoch"].append(ep)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(
                f"  [{arch} {opt_name} lr={lr}] ep {ep}/{epochs}: train_loss={train_loss:.3f} "
                f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} ({time.perf_counter()-ep_t0:.1f}s)"
            )

    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    val_acc, val_loss, _, _ = evaluate(model, X, y, val_idx)
    test_acc, test_loss, test_pred, test_true = evaluate(model, X, y, idx["test"])
    test_macro_f1 = float(f1_score(test_true, test_pred, average="macro", zero_division=0))
    result = {
        "arch": arch,
        "optimizer": opt_name,
        "lr": lr,
        "epochs": epochs,
        "train_samples": int(len(tr_idx)),
        "params": count_params(model),
        "best_epoch": int(best_epoch),
        "best_val_acc": round(float(val_acc), 4),
        "val_loss": round(float(val_loss), 4),
        "test_acc": round(float(test_acc), 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "time_s": round(train_time, 2),
        "diverged": diverged,
        "history": history,
    }
    return result, model, test_pred, test_true


def target_lr_grid():
    return [1e-1, 1e-2, 1e-3, 1e-4]


def run_optimizer_lr_grid(X, y, idx) -> pd.DataFrame:
    opt_names = ["Adam", "SGD", "RMSprop"]
    lrs = target_lr_grid()
    rows = []
    hist_by_key = {}
    GRID_TRAIN = 8000
    GRID_EPOCHS = 5
    for opt in opt_names:
        for lr in lrs:
            print(f"Grid run: {opt} lr={lr:g} ...", flush=True)
            res, _, _, _ = train_model(
                "CNN", X, y, idx, opt, lr, epochs=GRID_EPOCHS, train_subset=GRID_TRAIN, seed=42
            )
            hist_by_key[(opt, lr)] = res.pop("history")
            rows.append(res)
            print(
                f"   -> val_acc={res['best_val_acc']:.3f} test_acc={res['test_acc']:.3f} "
                f"best_ep={res['best_epoch']} time={res['time_s']}s diverged={res['diverged']}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "cv_dl_optimizer_lr_grid.csv", index=False)
    return df, hist_by_key


def plot_grid(df: pd.DataFrame, hist_by_key: Dict) -> None:
    opt_names = ["Adam", "SGD", "RMSprop"]
    lrs = target_lr_grid()
    # heatmap of val / test accuracy
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
    for ax, metric, title in [(axes[0], "best_val_acc", "Validation accuracy (%)"), (axes[1], "test_acc", "Test accuracy (%)")]:
        mat = np.full((len(opt_names), len(lrs)), np.nan)
        for i, opt in enumerate(opt_names):
            for j, lr in enumerate(lrs):
                r = df[(df["optimizer"] == opt) & (np.isclose(df["lr"], lr))]
                if len(r):
                    mat[i, j] = r.iloc[0][metric] * 100
        im = ax.imshow(mat, cmap="YlGnBu", vmin=np.nanmin(mat) if not np.all(np.isnan(mat)) else 0, vmax=100)
        for i in range(len(opt_names)):
            for j in range(len(lrs)):
                val = mat[i, j]
                txt = "diverge" if math.isnan(val) else f"{val:.1f}"
                ax.text(j, i, txt, ha="center", va="center",
                        color="white" if (not math.isnan(val) and val > 78) else "black", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(lrs)), [f"{v:g}" for v in lrs])
        ax.set_yticks(range(len(opt_names)), opt_names)
        ax.set_xlabel("Learning rate")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("CNN optimizer × learning-rate grid (8k train crops, 5 epochs)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.99, 0.9))
    fig.savefig(FIG_DIR / "res_cv_dl_lr_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # convergence curves: one panel per optimizer, lines per LR
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    colors = {1e-1: "#dc2626", 1e-2: "#d97706", 1e-3: "#16a34a", 1e-4: "#2563eb"}
    for ax, opt in zip(axes, opt_names):
        for lr in lrs:
            h = hist_by_key[(opt, lr)]
            accs = [np.nan if v is None else v for v in h["val_acc"]]
            ax.plot(h["epoch"], accs, marker="o", ms=3.5, lw=1.8, color=colors[lr], label=f"lr={lr:g}")
        ax.set_title(opt)
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Validation accuracy")
    fig.suptitle("Validation learning curves by optimizer and learning rate", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG_DIR / "res_cv_dl_convergence.png", bbox_inches="tight")
    plt.close(fig)

    # optimizer best accuracy & time
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    best_rows = df.sort_values("best_val_acc", ascending=False).groupby("optimizer").head(1).set_index("optimizer").loc[opt_names]
    ax = axes[0]
    bars = ax.bar(opt_names, best_rows["best_val_acc"] * 100, color=[PALETTE["secondary"], PALETTE["success"], PALETTE["purple"]])
    for b, (_, r) in zip(bars, best_rows.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%\nlr={r['lr']:g}", ha="center", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Best validation accuracy (%)")
    ax.set_title("Best configuration per optimizer")
    ax = axes[1]
    bars = ax.bar(opt_names, best_rows["time_s"], color="#94a3b8")
    for b, v in zip(bars, best_rows["time_s"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}s", ha="center", fontsize=8)
    ax.set_ylabel("Training time (s)")
    ax.set_title("Training cost (5 epochs, 8k crops)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "res_cv_dl_optimizer_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_errors(model, pred, y_true, X_test_raw, label, prefix, model_name):
    cm = confusion_matrix(y_true, pred, labels=np.arange(NUM_CLASSES))
    per_cls = classification_report(y_true, pred, labels=np.arange(NUM_CLASSES), target_names=list(ALPHABET), output_dict=True, zero_division=0)
    per_class_df = pd.DataFrame(
        {
            "char": list(ALPHABET),
            "precision": [per_cls[c]["precision"] for c in ALPHABET],
            "recall": [per_cls[c]["recall"] for c in ALPHABET],
            "f1": [per_cls[c]["f1-score"] for c in ALPHABET],
            "support": [per_cls[c]["support"] for c in ALPHABET],
        }
    )
    per_class_df.to_csv(TABLES_DIR / f"{prefix}_per_class_best.csv", index=False)
    pd.DataFrame(cm, index=list(ALPHABET), columns=list(ALPHABET)).to_csv(TABLES_DIR / f"{prefix}_confusion_best.csv")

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
    ax.set_title(f"Confusion matrix — {model_name} (raw counts)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Row-normalized rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{prefix}_confusion_best.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.4))
    cols = [PALETTE["secondary"] if c.isdigit() else PALETTE["primary"] for c in per_class_df["char"]]
    ax.bar(per_class_df["char"], per_class_df["f1"] * 100, color=cols)
    ax.set_ylim(0, 105)
    ax.set_ylabel("F1-score (%)")
    ax.set_title(f"Per-character F1 — {model_name}")
    for _, r in per_class_df.nsmallest(6, "f1").iterrows():
        ax.text(r["char"], r["f1"] * 100 + 1.2, f"{r['f1']*100:.0f}", ha="center", fontsize=7, color=PALETTE["danger"])
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{prefix}_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    wrong = np.where(pred != y_true)[0]
    rng = np.random.default_rng(3)
    if len(wrong) > 24:
        wrong = rng.choice(wrong, size=24, replace=False)
    n = len(wrong)
    if n:
        cols_n = 6
        rows_n = int(np.ceil(n / cols_n))
        fig, axes = plt.subplots(rows_n, cols_n, figsize=(10.5, rows_n * 1.85))
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, wi in zip(axes.ravel(), wrong):
            ax.imshow(X_test_raw[wi], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"true: {IDX_TO_CHAR[y_true[wi]]}\npred: {IDX_TO_CHAR[pred[wi]]}", fontsize=8, color=PALETTE["danger"])
            ax.axis("off")
        fig.suptitle(f"Misclassified character crops — {model_name}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(FIG_DIR / f"{prefix}_errors.png", bbox_inches="tight")
        plt.close(fig)
    return per_class_df


def main() -> None:
    apply_plot_style()
    set_seed(42)
    print("Loading synthetic character data...")
    X, y, idx = load_tensors()
    print({k: int(len(v)) for k, v in idx.items()})

    # ---- 1) Optimizer x LR grid --------------------------------------
    grid_df, hist_by_key = run_optimizer_lr_grid(X, y, idx)
    plot_grid(grid_df, hist_by_key)

    valid = grid_df[~grid_df["diverged"]].copy()
    best_row = valid.sort_values(["best_val_acc", "time_s"], ascending=[False, True]).iloc[0]
    best_opt, best_lr = best_row["optimizer"], float(best_row["lr"])
    print(f"\nBest grid config: {best_opt}, lr={best_lr:g} (val acc={best_row['best_val_acc']:.4f})")

    # ---- 2) Final CNN on full train split ----------------------------
    print("\nTraining final CNN on full train split...")
    final_cnn_res, final_cnn, test_pred_cnn, test_true = train_model(
        "CNN", X, y, idx, best_opt, best_lr, epochs=14, train_subset=None, seed=42, verbose=True
    )
    final_cnn_res.pop("history", None)
    # Save model weights
    torch.save(final_cnn.state_dict(), MODELS_DIR / "cv_char_cnn_best.pt")
    # Raw test images for plotting
    X_raw = np.load(DATA_DIR / "cv_synth_chars.npz")["X"]
    test_idx_np = idx["test"].numpy()
    X_test_raw = X_raw[test_idx_np]
    per_class_cnn = plot_confusion_and_errors(
        final_cnn, test_pred_cnn, test_true, X_test_raw, best_opt, "res_cv_dl", f"CNN ({best_opt}, lr={best_lr:g})"
    )
    final_cnn_metrics = {
        **final_cnn_res,
        "precision": float(precision_score(test_true, test_pred_cnn, average="macro", zero_division=0)),
        "recall": float(recall_score(test_true, test_pred_cnn, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(test_true, test_pred_cnn, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(test_true, test_pred_cnn, average="weighted", zero_division=0)),
        "params": count_params(final_cnn),
    }
    # single-sample CPU latency
    single_times = []
    final_cnn.eval()
    with torch.no_grad():
        sample = X[idx["test"][:1]]
        for _ in range(3):
            final_cnn(sample)
        for i in range(100):
            t0 = time.perf_counter()
            final_cnn(X[idx["test"][i : i + 1]])
            single_times.append((time.perf_counter() - t0) * 1000.0)
    final_cnn_metrics["single_inference_ms"] = round(float(np.median(single_times)), 3)
    print(f"Final CNN: test_acc={final_cnn_metrics['test_acc']:.4f} macroF1={final_cnn_metrics['macro_f1']:.4f}")

    # ---- 3) MLP ablation with best optimizer/LR ----------------------
    print("\nTraining MLP ablation (same optimizer & LR)...")
    mlp_res, mlp_model, test_pred_mlp, _ = train_model(
        "MLP", X, y, idx, best_opt, best_lr, epochs=14, train_subset=None, seed=42, verbose=False
    )
    mlp_res.pop("history", None)
    mlp_metrics = {
        **mlp_res,
        "precision": float(precision_score(test_true, test_pred_mlp, average="macro", zero_division=0)),
        "recall": float(recall_score(test_true, test_pred_mlp, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(test_true, test_pred_mlp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(test_true, test_pred_mlp, average="weighted", zero_division=0)),
    }
    print(f"MLP: test_acc={mlp_metrics['test_acc']:.4f} macroF1={mlp_metrics['macro_f1']:.4f}")

    # ---- 4) Combined comparison plot & table -------------------------
    classical = []
    cls_path = METRICS_DIR / "cv_classical_metrics.json"
    if cls_path.exists():
        cj = json.loads(Path(cls_path).read_text(encoding="utf-8"))
        classical = cj["results"]
    comparison_rows = [
        {"model": r["model"], "family": "Classical ML", "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
         "train_time_s": r["train_time_s"], "single_inference_ms": r.get("single_inference_ms")}
        for r in classical
    ]
    comparison_rows.append({"model": "MLP (PyTorch)", "family": "Neural network", "accuracy": mlp_metrics["test_acc"],
                            "macro_f1": mlp_metrics["macro_f1"], "train_time_s": mlp_metrics["time_s"],
                            "single_inference_ms": None})
    comparison_rows.append({"model": f"CNN (PyTorch, {best_opt})", "family": "Neural network", "accuracy": final_cnn_metrics["test_acc"],
                            "macro_f1": final_cnn_metrics["macro_f1"], "train_time_s": final_cnn_metrics["time_s"],
                            "single_inference_ms": final_cnn_metrics["single_inference_ms"]})
    comp_df = pd.DataFrame(comparison_rows).sort_values("accuracy", ascending=True)
    comp_df.to_csv(TABLES_DIR / "cv_model_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    colors = [PALETTE["primary"] if f == "Classical ML" else PALETTE["accent"] for f in comp_df["family"]]
    y_pos = np.arange(len(comp_df))
    ax = axes[0]
    ax.barh(y_pos - 0.18, comp_df["accuracy"] * 100, height=0.36, color=colors, label="accuracy")
    ax.barh(y_pos + 0.18, comp_df["macro_f1"] * 100, height=0.36, color="#94a3b8", label="macro F1")
    ax.set_yticks(y_pos, comp_df["model"], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score (%)")
    ax.set_title("All CV models — character recognition")
    ax.legend(fontsize=8, loc="lower right")
    for i, (_, r) in enumerate(comp_df.iterrows()):
        ax.text(r["accuracy"] * 100 + 0.6, i - 0.18, f"{r['accuracy']*100:.1f}", va="center", fontsize=7.5)
    ax = axes[1]
    ax.barh(y_pos, comp_df["train_time_s"], color=colors)
    ax.set_yticks(y_pos, comp_df["model"], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Training time (s, log scale)")
    ax.set_title("Training cost comparison")
    for i, v in enumerate(comp_df["train_time_s"]):
        ax.text(v * 1.12, i, f"{v:.1f}s" if v < 10 else f"{v:.0f}s", va="center", fontsize=7.5)
    fig.suptitle("Classical ML vs neural networks on 32×32 character crops", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_DIR / "res_cv_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    save_json(
        METRICS_DIR / "cv_dl_metrics.json",
        {
            "best_config": {"optimizer": best_opt, "learning_rate": best_lr},
            "grid": grid_df.to_dict(orient="records"),
            "final_cnn": final_cnn_metrics,
            "mlp": mlp_metrics,
            "final_cnn_per_class": per_class_cnn.to_dict(orient="records"),
            "model_comparison": comparison_rows,
            "test_split_size": int(len(idx["test"])),
        },
    )
    print("Deep learning CV experiments complete.")


if __name__ == "__main__":
    main()
