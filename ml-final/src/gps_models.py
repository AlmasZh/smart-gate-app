"""GPS geofence-trigger models: naive rule vs classical ML vs neural network.

Target: should_trigger (1 = homeowner vehicle is approaching the gate and the
system should wake the camera / open the gate). Split is strictly by trip id.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from common import (
    DATA_DIR,
    FIG_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PALETTE,
    TABLES_DIR,
    apply_plot_style,
    save_json,
    set_seed,
)

torch.set_num_threads(min(8, torch.get_num_threads()))
DEVICE = torch.device("cpu")

FEATURE_COLS = [
    "distance_m",
    "accuracy_m",
    "speed_kmh",
    "heading_alignment",
    "cross_track_m",
    "along_track_m",
    "closing_speed_ms",
    "closing_speed_kmh",
    "speed_delta_kmh",
    "accel_ms2",
    "dist_mean_5",
    "dist_std_5",
    "dist_slope_5_ms",
    "speed_mean_5",
    "heading_align_mean_5",
    "min_distance_so_far_m",
    "distance_drop_total_m",
    "distance_ratio_to_start",
    "in_zone_time_s",
    "stopped_time_s",
    "dt_s",
    "has_fix_gap",
]


class TriggerMLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_gps():
    df = pd.read_csv(DATA_DIR / "gps_dataset.csv")
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return df, train, val, test


def metric_block(y_true, pred, prob) -> Dict:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    if prob is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


class SklearnAdapter:
    def __init__(self, model, name, has_proba):
        self.model = model
        self.name = name
        self.has_proba = has_proba

    def predict_proba(self, X):
        if self.has_proba:
            return self.model.predict_proba(X)[:, 1]
        # decision function -> sigmoid for plotting only
        s = self.model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-s))

    def predict(self, X, threshold: float = 0.5):
        if self.has_proba:
            return (self.predict_proba(X) >= threshold).astype(int)
        return self.model.predict(X)


def single_latency_ms(predict_fn, X_sample, n=100) -> float:
    times = []
    for i in range(min(n, len(X_sample))):
        t0 = time.perf_counter()
        predict_fn(X_sample[i : i + 1])
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def tune_classical(train, val):
    Xtr, ytr = train[FEATURE_COLS].values, train["should_trigger"].values
    Xv, yv = val[FEATURE_COLS].values, val["should_trigger"].values
    tuning_rows = []

    # Logistic regression C
    best_lr = None
    for C in [0.1, 1.0, 10.0]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=42))
        clf.fit(Xtr, ytr)
        f1 = f1_score(yv, clf.predict(Xv), zero_division=0)
        tuning_rows.append({"model": "Logistic Regression", "params": f"C={C}", "val_f1": round(float(f1), 4)})
        if best_lr is None or f1 > best_lr[0]:
            best_lr = (f1, C)
    lr_best = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best_lr[1], max_iter=2000, class_weight="balanced", random_state=42),
    )

    # Random forest grid
    best_rf = None
    for depth in [10, 16, None]:
        for leaf in [1, 2]:
            clf = RandomForestClassifier(
                n_estimators=260, max_depth=depth, min_samples_leaf=leaf,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42,
            )
            clf.fit(Xtr, ytr)
            f1 = f1_score(yv, clf.predict(Xv), zero_division=0)
            tuning_rows.append({"model": "Random Forest", "params": f"max_depth={depth}, min_leaf={leaf}", "val_f1": round(float(f1), 4)})
            if best_rf is None or f1 > best_rf[0]:
                best_rf = (f1, depth, leaf)
    rf_best = RandomForestClassifier(
        n_estimators=300, max_depth=best_rf[1], min_samples_leaf=best_rf[2],
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )

    # HistGradientBoosting grid
    best_hgb = None
    for lrate in [0.05, 0.10]:
        for iters in [200, 350]:
            clf = HistGradientBoostingClassifier(
                learning_rate=lrate, max_iter=iters, max_leaf_nodes=31, l2_regularization=1.0,
                class_weight="balanced", random_state=42, early_stopping=False,
            )
            clf.fit(Xtr, ytr)
            f1 = f1_score(yv, clf.predict(Xv), zero_division=0)
            tuning_rows.append({"model": "HistGradientBoosting", "params": f"lr={lrate}, max_iter={iters}", "val_f1": round(float(f1), 4)})
            if best_hgb is None or f1 > best_hgb[0]:
                best_hgb = (f1, lrate, iters)
    hgb_best = HistGradientBoostingClassifier(
        learning_rate=best_hgb[1], max_iter=best_hgb[2], max_leaf_nodes=31, l2_regularization=1.0,
        class_weight="balanced", random_state=42, early_stopping=False,
    )

    # RBF SVM (fixed reasonable hyperparams; expensive to grid)
    svc_best = SVC(C=2.0, gamma="scale", class_weight="balanced", cache_size=800, random_state=42)

    pd.DataFrame(tuning_rows).to_csv(TABLES_DIR / "gps_classical_tuning.csv", index=False)
    print("Classical tuning complete:")
    print(f"  LogReg best C={best_lr[1]} valF1={best_lr[0]:.4f}")
    print(f"  RF best depth={best_rf[1]} leaf={best_rf[2]} valF1={best_rf[0]:.4f}")
    print(f"  HistGB best lr={best_hgb[1]} iters={best_hgb[2]} valF1={best_hgb[0]:.4f}")
    return {
        "Logistic Regression": SklearnAdapter(lr_best, "Logistic Regression", True),
        "Random Forest": SklearnAdapter(rf_best, "Random Forest", True),
        "HistGradientBoosting": SklearnAdapter(hgb_best, "HistGradientBoosting", True),
        "RBF SVM": SklearnAdapter(svc_best, "RBF SVM", False),
    }


def train_mlp_once(
    Xtr, ytr, Xv, yv, Xte, yte, opt_name: str, lr: float, epochs: int = 30, seed: int = 42, verbose: bool = False
):
    set_seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    train_ds = TensorDataset(torch.from_numpy(Xtr.astype(np.float32)), torch.from_numpy(ytr.astype(np.float32)))
    loader = DataLoader(train_ds, batch_size=256, shuffle=True, generator=g)
    model = TriggerMLP(Xtr.shape[1]).to(DEVICE)
    if opt_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif opt_name == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
    elif opt_name == "RMSprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(opt_name)
    pos = float(ytr.sum())
    neg = float(len(ytr) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def predict_logits(X):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.from_numpy(X[i : i + 1024].astype(np.float32))
                outs.append(torch.sigmoid(model(xb)).numpy())
        return np.concatenate(outs)

    history = {"epoch": [], "train_loss": [], "val_f1": [], "val_acc": [], "val_loss": []}
    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    t0 = time.perf_counter()
    diverged = False
    yv_arr = yv.astype(int)
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        tot_n = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item()) * len(yb)
            tot_n += len(yb)
        if diverged:
            break
        val_prob = predict_logits(Xv)
        val_pred = (val_prob >= 0.5).astype(int)
        val_f1 = f1_score(yv_arr, val_pred, zero_division=0)
        val_acc = accuracy_score(yv_arr, val_pred)
        # validation loss with plain BCE (without weight) for monitoring
        eps = 1e-7
        val_loss = float(-np.mean(yv_arr * np.log(val_prob + eps) + (1 - yv_arr) * np.log(1 - val_prob + eps)))
        history["epoch"].append(ep)
        history["train_loss"].append(round(tot_loss / max(tot_n, 1), 4))
        history["val_f1"].append(round(float(val_f1), 4))
        history["val_acc"].append(round(float(val_acc), 4))
        history["val_loss"].append(round(val_loss, 4))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (ep == 1 or ep % 5 == 0):
            print(f"    [MLP {opt_name} lr={lr:g}] ep {ep}: val_f1={val_f1:.4f} val_acc={val_acc:.4f}")
    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    val_prob = predict_logits(Xv)
    test_prob = predict_logits(Xte)
    yv_int = yv_arr
    yte_int = yte.astype(int)
    res = {
        "optimizer": opt_name,
        "lr": lr,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_f1": round(float(best_val_f1 if best_val_f1 >= 0 else 0.0), 4),
        "val": metric_block(yv_int, (val_prob >= 0.5).astype(int), val_prob),
        "test": metric_block(yte_int, (test_prob >= 0.5).astype(int), test_prob),
        "time_s": round(elapsed, 3),
        "diverged": diverged,
        "history": history,
    }
    return res, model, test_prob


def plot_mlp_grid(df: pd.DataFrame, hist_by_key: Dict) -> None:
    opts = ["Adam", "SGD", "RMSprop"]
    lrs = [1e-2, 1e-3, 1e-4]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, metric, title in [(axes[0], "best_val_f1", "Validation F1 (%)"), (axes[1], "test_f1", "Test F1 (%)")]:
        mat = np.full((len(opts), len(lrs)), np.nan)
        for i, opt in enumerate(opts):
            for j, lr in enumerate(lrs):
                r = df[(df["optimizer"] == opt) & (np.isclose(df["lr"], lr))]
                if len(r):
                    mat[i, j] = r.iloc[0][metric] * 100
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100)
        for i in range(len(opts)):
            for j in range(len(lrs)):
                v = mat[i, j]
                ax.text(j, i, "diverge" if np.isnan(v) else f"{v:.1f}", ha="center", va="center",
                        color="white" if (not np.isnan(v) and v > 80) else "black", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(lrs)), [f"{v:g}" for v in lrs])
        ax.set_yticks(range(len(opts)), opts)
        ax.set_xlabel("Learning rate")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("GPS MLP optimizer × learning-rate grid", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG_DIR / "res_gps_dl_lr_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1), sharey=True)
    colors = {1e-2: "#dc2626", 1e-3: "#16a34a", 1e-4: "#2563eb"}
    for ax, opt in zip(axes, opts):
        for lr in lrs:
            h = hist_by_key[(opt, lr)]
            ax.plot(h["epoch"], h["val_f1"], marker="o", ms=3, lw=1.8, color=colors[lr], label=f"lr={lr:g}")
        ax.set_title(opt)
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("Validation F1")
    fig.suptitle("GPS MLP validation F1 learning curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG_DIR / "res_gps_dl_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_results(y_test, models_pred, model_probs, best_name, importance_df, roc_data):
    # ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    colors = [PALETTE["secondary"], PALETTE["success"], PALETTE["accent"], PALETTE["purple"], PALETTE["danger"]]
    for (name, prob), c in zip(model_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, lw=2, color=c, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — gate trigger classification")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    for (name, prob), c in zip(model_probs.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        ax.plot(rec, prec, lw=2, color=c, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall curves")
    ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("GPS trigger models — threshold-free performance", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / "res_gps_roc_pr.png", bbox_inches="tight")
    plt.close(fig)

    # Confusion matrix for best model
    pred = models_pred[best_name]
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight="bold")
    ax.set_xticks([0, 1], ["Predicted 0\n(no trigger)", "Predicted 1\n(trigger)"])
    ax.set_yticks([0, 1], ["True 0", "True 1"])
    ax.set_title(f"Confusion matrix — {best_name} (test trips)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "res_gps_confusion_best.png", bbox_inches="tight")
    plt.close(fig)

    # Feature importance
    top = importance_df.head(14).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.barh(top["feature"], top["importance"], color=PALETTE["primary"])
    ax.set_xlabel("Drop in F1 / accuracy when feature is shuffled")
    ax.set_title("Permutation importance — best classical tree model (test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "res_gps_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    apply_plot_style()
    set_seed(42)
    df, train, val, test = load_gps()
    Xtr_raw, ytr = train[FEATURE_COLS].values.astype(np.float64), train["should_trigger"].values.astype(int)
    Xv_raw, yv = val[FEATURE_COLS].values.astype(np.float64), val["should_trigger"].values.astype(int)
    Xte_raw, yte = test[FEATURE_COLS].values.astype(np.float64), test["should_trigger"].values.astype(int)
    print(f"Rows: train={len(train)} val={len(val)} test={len(test)} | test positives={int(yte.sum())}")

    results = {}
    probs = {}
    preds = {}

    # ---- Naive rule ---------------------------------------------------
    rule_score = 50.0 - test["distance_m"].values  # score for ROC
    rule_pred = (test["distance_m"].values <= 50).astype(int)
    res_rule = metric_block(yte, rule_pred, rule_score)
    res_rule.update({"model": "Naive rule (distance ≤ 50 m)", "family": "Rule baseline", "train_time_s": 0.0,
                     "single_inference_ms": 0.002})
    results["Naive rule (distance ≤ 50 m)"] = res_rule
    probs["Naive rule (distance ≤ 50 m)"] = 1.0 / (1.0 + np.exp(-rule_score / 20.0))
    preds["Naive rule (distance ≤ 50 m)"] = rule_pred
    print(f"Naive rule: acc={res_rule['accuracy']:.4f} F1={res_rule['f1']:.4f} recall={res_rule['recall']:.4f} "
          f"FP={res_rule['fp']} FN={res_rule['fn']}")

    # ---- Classical ML -------------------------------------------------
    classical = tune_classical(train, val)
    fitted = {}
    for name, adapter in classical.items():
        print(f"\nFitting final {name}...")
        t0 = time.perf_counter()
        if name == "RBF SVM":
            adapter.model.fit(Xtr_raw, ytr)
        else:
            adapter.model.fit(Xtr_raw, ytr)
        train_time = time.perf_counter() - t0
        prob_test = adapter.predict_proba(Xte_raw)
        pred_test = adapter.predict(Xte_raw)
        m = metric_block(yte, pred_test, prob_test)
        m.update({"model": name, "family": "Classical ML", "train_time_s": round(train_time, 2),
                  "single_inference_ms": round(single_latency_ms(adapter.predict, Xte_raw), 3)})
        results[name] = m
        probs[name] = prob_test
        preds[name] = pred_test
        fitted[name] = adapter
        print(f"  {name}: acc={m['accuracy']:.4f} F1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f} train={train_time:.2f}s")

    # ---- MLP optimizer/LR grid ---------------------------------------
    scaler = StandardScaler().fit(Xtr_raw)
    Xtr = scaler.transform(Xtr_raw)
    Xv = scaler.transform(Xv_raw)
    Xte = scaler.transform(Xte_raw)

    print("\nRunning MLP optimizer × LR grid...")
    grid_rows = []
    hist_by_key = {}
    for opt in ["Adam", "SGD", "RMSprop"]:
        for lr in [1e-2, 1e-3, 1e-4]:
            res, _, test_prob = train_mlp_once(Xtr, ytr, Xv, yv, Xte, yte, opt, lr, epochs=25, seed=42)
            hist_by_key[(opt, lr)] = res.pop("history")
            row = {
                "optimizer": opt, "lr": lr, "epochs": res["epochs"], "best_epoch": res["best_epoch"],
                "best_val_f1": res["best_val_f1"], "test_f1": round(res["test"]["f1"], 4),
                "test_acc": round(res["test"]["accuracy"], 4), "test_roc_auc": round(res["test"]["roc_auc"], 4),
                "time_s": res["time_s"], "diverged": res["diverged"],
            }
            grid_rows.append(row)
            print(f"  MLP {opt} lr={lr:g}: valF1={row['best_val_f1']:.4f} testF1={row['test_f1']:.4f} "
                  f"best_epoch={row['best_epoch']} time={row['time_s']:.2f}s")
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(TABLES_DIR / "gps_mlp_optimizer_lr_grid.csv", index=False)
    plot_mlp_grid(grid_df, hist_by_key)
    best_grid = grid_df.sort_values(["best_val_f1", "time_s"], ascending=[False, True]).iloc[0]
    best_opt, best_lr = best_grid["optimizer"], float(best_grid["lr"])
    print(f"Best MLP config: {best_opt}, lr={best_lr:g}")

    final_mlp_res, mlp_model, test_prob_mlp = train_mlp_once(
        Xtr, ytr, Xv, yv, Xte, yte, best_opt, best_lr, epochs=40, seed=42, verbose=True
    )
    final_mlp_res.pop("history", None)
    # latency
    mlp_model.eval()

    def mlp_predict_proba(X):
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.from_numpy(X[i : i + 1024].astype(np.float32))
                outs.append(torch.sigmoid(mlp_model(xb)).numpy())
        return np.concatenate(outs)

    mlp_pred = (test_prob_mlp >= 0.5).astype(int)
    m_mlp = final_mlp_res["test"]
    m_mlp.update({
        "model": f"MLP ({best_opt}, lr={best_lr:g})",
        "family": "Neural network",
        "train_time_s": final_mlp_res["time_s"],
        "single_inference_ms": round(single_latency_ms(mlp_predict_proba, Xte, n=100), 3),
        "val": final_mlp_res["val"],
    })
    mlp_name = m_mlp["model"]
    results[mlp_name] = m_mlp
    probs[mlp_name] = test_prob_mlp
    preds[mlp_name] = mlp_pred

    # ---- Comparison table --------------------------------------------
    comp_rows = []
    for name, m in results.items():
        comp_rows.append({
            "model": name, "family": m["family"],
            "accuracy": round(m["accuracy"], 4), "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4), "f1": round(m["f1"], 4),
            "roc_auc": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
            "pr_auc": round(m["pr_auc"], 4) if m["pr_auc"] is not None else None,
            "false_positive_rate": round(m["false_positive_rate"], 4),
            "false_negative_rate": round(m["false_negative_rate"], 4),
            "train_time_s": m["train_time_s"],
            "single_inference_ms": m["single_inference_ms"],
        })
    comp_df = pd.DataFrame(comp_rows).sort_values("f1", ascending=False)
    comp_df.to_csv(TABLES_DIR / "gps_model_comparison.csv", index=False)
    print("\n=== GPS model comparison (test) ===")
    print(comp_df.to_string(index=False))

    # Best model by test F1? For reporting use best validation F1 to avoid test leakage.
    # Selection: best val F1. Compute val F1 for each model quickly using stored fitted models.
    val_scores = {}
    for name, adapter in classical.items():
        vp = adapter.predict(Xv_raw)
        val_scores[name] = float(f1_score(yv, vp, zero_division=0))
    val_scores["Naive rule (distance ≤ 50 m)"] = float(f1_score(yv, (val["distance_m"].values <= 50).astype(int), zero_division=0))
    val_scores[mlp_name] = float(final_mlp_res["val"]["f1"])
    best_name = max(val_scores, key=val_scores.get)
    print("Best model selected on validation F1:", best_name, "->", round(val_scores[best_name], 4))

    # ---- Feature importance (permutation) ----------------------------
    tree_name = "Random Forest"
    # permutation importance uses model on unscaled raw features
    rf_adapter = fitted[tree_name]
    Xte_perm = Xte_raw[: min(4000, len(Xte_raw))]
    yte_perm = yte[: min(4000, len(yte))]
    pi = permutation_importance(
        rf_adapter.model, Xte_perm, yte_perm, scoring="f1", n_repeats=5, random_state=42, n_jobs=-1
    )
    importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": pi.importances_mean,
        "std": pi.importances_std,
    }).sort_values("importance", ascending=False)
    importance_df.to_csv(TABLES_DIR / "gps_feature_importance.csv", index=False)
    # RF impurity importance for reference
    imp_imp = pd.DataFrame({"feature": FEATURE_COLS, "impurity_importance": rf_adapter.model.feature_importances_}).sort_values("impurity_importance", ascending=False)
    imp_imp.to_csv(TABLES_DIR / "gps_rf_impurity_importance.csv", index=False)

    # ---- Threshold analysis for best model ---------------------------
    best_val_scores = None
    if best_name in classical:
        best_val_scores = classical[best_name].predict_proba(Xv_raw)
    elif best_name == mlp_name:
        best_val_scores = None
    # compute MLP val probs if needed
    mlp_model.eval()
    with torch.no_grad():
        val_prob_mlp = torch.sigmoid(mlp_model(torch.from_numpy(Xv.astype(np.float32)))).numpy()
    if best_name == mlp_name:
        best_val_scores = val_prob_mlp
    elif best_name == "Naive rule (distance ≤ 50 m)":
        best_val_scores = 1.0 / (1.0 + np.exp(-(50.0 - val["distance_m"].values) / 20.0))
    thresholds = np.linspace(0.05, 0.95, 91)
    thr_rows = []
    for thr in thresholds:
        pred_v = (best_val_scores >= thr).astype(int)
        p = precision_score(yv, pred_v, zero_division=0)
        r = recall_score(yv, pred_v, zero_division=0)
        f = f1_score(yv, pred_v, zero_division=0)
        thr_rows.append({"threshold": float(thr), "precision": p, "recall": r, "f1": f})
    thr_df = pd.DataFrame(thr_rows)
    best_thr_row = thr_df.sort_values("f1", ascending=False).iloc[0]
    tuned_thr = float(best_thr_row["threshold"])
    # test metrics at tuned threshold using best model raw prob source
    if best_name == mlp_name:
        test_scores_best = test_prob_mlp
    elif best_name in classical:
        test_scores_best = probs[best_name]
    else:
        test_scores_best = probs[best_name]
    tuned_pred = (test_scores_best >= tuned_thr).astype(int)
    tuned_metrics = metric_block(yte, tuned_pred, test_scores_best)
    tuned_metrics.update({
        "threshold": round(tuned_thr, 3),
        "model": best_name,
        "val_f1_at_threshold": round(float(best_thr_row["f1"]), 4),
    })

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.plot(thr_df["threshold"], thr_df["precision"], label="precision", color=PALETTE["secondary"])
    ax.plot(thr_df["threshold"], thr_df["recall"], label="recall", color=PALETTE["success"])
    ax.plot(thr_df["threshold"], thr_df["f1"], label="F1", color=PALETTE["accent"], lw=2.3)
    ax.axvline(0.5, color="#64748b", ls="--", lw=1, label="default 0.5")
    ax.axvline(tuned_thr, color="#dc2626", ls=":", lw=1.4, label=f"best val F1 threshold={tuned_thr:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold analysis — {best_name} (validation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "res_gps_threshold_analysis.png", bbox_inches="tight")
    plt.close(fig)

    plot_results(yte, preds, probs, best_name, importance_df, None)

    # ---- Export MLP weights for backend integration (pure numpy) -----
    export = {
        "feature_columns": FEATURE_COLS,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "optimizer": best_opt,
        "learning_rate": best_lr,
        "threshold": tuned_thr if best_name == mlp_name else 0.5,
        "state_dict": {k: v.detach().cpu().numpy().tolist() for k, v in mlp_model.state_dict().items()},
    }
    save_json(MODELS_DIR / "gps_mlp_model.json", export)
    torch.save(mlp_model.state_dict(), MODELS_DIR / "gps_mlp_model.pt")

    save_json(
        METRICS_DIR / "gps_model_metrics.json",
        {
            "feature_columns": FEATURE_COLS,
            "mlp_best_config": {"optimizer": best_opt, "learning_rate": best_lr},
            "mlp_grid": grid_rows,
            "validation_f1_by_model": {k: round(v, 4) for k, v in val_scores.items()},
            "best_model_by_val_f1": best_name,
            "model_results": results,
            "comparison": comp_rows,
            "tuned_threshold": {"model": best_name, "threshold": round(tuned_thr, 3), "test_metrics": tuned_metrics},
            "top_features_permutation": importance_df.head(15).to_dict(orient="records"),
            "mlp_final": final_mlp_res,
        },
    )
    print("GPS modeling complete.")


if __name__ == "__main__":
    main()
