"""Exploratory Data Analysis for the synthetic GPS gate-approach dataset."""
from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

from common import (
    DATA_DIR,
    FIG_DIR,
    METRICS_DIR,
    PALETTE,
    TABLES_DIR,
    apply_plot_style,
    save_json,
)
from gps_simulate import HOME_LAT, HOME_LON, TRIGGER_RADIUS_M, haversine_m

TYPE_COLORS = {
    "approach": "#16a34a",
    "pass_by": "#d97706",
    "leave": "#2563eb",
    "parked": "#64748b",
    "abort": "#7c3aed",
}
TYPE_LABELS = {
    "approach": "Approach (triggers near gate)",
    "pass_by": "Pass by on nearby road",
    "leave": "Leaving the gate",
    "parked": "Parked / creeping nearby",
    "abort": "Approach then turn away",
}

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


def plot_map(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    # Thin out dense trips for a readable map: sample every second trip
    trips = df["trip_id"].unique()
    keep = set(trips[::2])
    sub = df[df["trip_id"].isin(keep)]
    for ttype in ["parked", "leave", "abort", "pass_by", "approach"]:
        d = sub[sub["trip_type"] == ttype]
        ax.scatter(d["lon"], d["lat"], s=4 if ttype != "parked" else 6, alpha=0.30,
                   color=TYPE_COLORS[ttype], label=TYPE_LABELS[ttype], linewidths=0)
    ax.scatter([HOME_LON], [HOME_LAT], marker="*", s=420, color="#dc2626", edgecolor="white", zorder=5)
    ax.annotate("HOME GATE", (HOME_LON, HOME_LAT), xytext=(8, 8), textcoords="offset points",
                fontsize=10, fontweight="bold", color="#dc2626")
    deg_lat = TRIGGER_RADIUS_M / 111_320.0
    deg_lon = TRIGGER_RADIUS_M / (111_320.0 * math.cos(math.radians(HOME_LAT)))
    ax.add_patch(Circle((HOME_LON, HOME_LAT), radius=0.5 * (deg_lat + deg_lon) * 2, fill=False,
                        edgecolor="#dc2626", ls="--", lw=1.4, label="45 m trigger radius"))
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title("Synthetic GPS trips around the smart gate (Almaty)")
    ax.set_aspect(1.0 / math.cos(math.radians(HOME_LAT)))
    ax.legend(loc="upper right", fontsize=7.5, markerscale=2.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_gps_trajectories_map.png", bbox_inches="tight")
    plt.close(fig)


def plot_example_time_series(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharey=False)
    examples = [
        ("approach", "Approach → triggers (label = 1)"),
        ("pass_by", "Pass-by at ~30 m → must NOT trigger"),
        ("leave", "Leaving the gate → must NOT trigger"),
        ("parked", "Parked ~35 m from gate → must NOT trigger"),
    ]
    for ax, (ttype, title) in zip(axes.ravel(), examples):
        tids = df.loc[df["trip_type"] == ttype, "trip_id"].unique()
        # Choose a representative trip: prefer one that enters the 50m radius
        chosen = None
        for tid in tids:
            t = df[df["trip_id"] == tid]
            if t["distance_m"].min() < 50:
                chosen = t
                break
        if chosen is None:
            chosen = df[df["trip_id"] == tids[0]]
        ax.plot(chosen["t_sec"], chosen["distance_m"], color=TYPE_COLORS[ttype], lw=2, label="distance to gate")
        trig = chosen[chosen["should_trigger"] == 1]
        if len(trig):
            ax.scatter(trig["t_sec"], trig["distance_m"], s=22, color="#16a34a", zorder=4, label="should_trigger = 1")
        ax.axhline(TRIGGER_RADIUS_M, color="#dc2626", ls="--", lw=1.2, label="45 m trigger zone")
        ax.axhline(50, color="#64748b", ls=":", lw=1.0, label="naive 50 m rule")
        ax.set_title(f"{title}\nchosen trip: {chosen['trip_id'].iloc[0]}", fontsize=10)
        ax.set_xlabel("Trip time (s)")
        ax.set_ylabel("Distance to gate (m)")
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Why a pure distance geofence is not enough", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "eda_gps_time_series.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame) -> None:
    feats = [
        ("distance_m", "Distance to gate (m)"),
        ("speed_kmh", "GPS speed (km/h)"),
        ("heading_alignment", "Heading alignment cos(θ)"),
        ("closing_speed_ms", "Closing speed toward gate (m/s)"),
        ("dist_slope_5_ms", "5-fix distance slope (m/s)"),
        ("accuracy_m", "GPS accuracy (m)"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5))
    neg = df[df["should_trigger"] == 0]
    pos = df[df["should_trigger"] == 1]
    for ax, (col, label) in zip(axes.ravel(), feats):
        lo = min(neg[col].min(), pos[col].min())
        hi = max(neg[col].quantile(0.995), pos[col].quantile(0.995))
        bins = np.linspace(lo, hi, 45)
        ax.hist(neg[col].clip(lo, hi), bins=bins, density=True, alpha=0.55, color="#94a3b8", label="should_trigger = 0")
        ax.hist(pos[col].clip(lo, hi), bins=bins, density=True, alpha=0.6, color="#16a34a", label="should_trigger = 1")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.set_title(label)
        ax.legend(fontsize=7.5)
    fig.suptitle("Feature distributions by target class", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "eda_gps_feature_distributions.png", bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = ["should_trigger"] + FEATURE_COLS
    corr = df[cols].corr()["should_trigger"].drop("should_trigger").sort_values(key=abs, ascending=False)
    top = list(corr.index[:14])
    mat = df[top + ["should_trigger"]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(mat.index)), mat.index, fontsize=8)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.62 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Pearson r")
    ax.set_title("Correlation heatmap — top features with |r| vs target")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_gps_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_rule_analysis(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    # 1) distance vs speed scatter
    ax = axes[0]
    neg = df[df["should_trigger"] == 0]
    pos = df[df["should_trigger"] == 1]
    ax.scatter(neg["distance_m"], neg["speed_kmh"], s=4, alpha=0.18, color="#64748b", label="negative")
    ax.scatter(pos["distance_m"], pos["speed_kmh"], s=6, alpha=0.55, color="#16a34a", label="trigger positive")
    ax.axvline(50, color="#dc2626", ls="--", lw=1.2)
    ax.text(52, 62, "distance = 50 m", color="#dc2626", fontsize=8)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 70)
    ax.set_xlabel("Distance to gate (m)")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title("Distance vs speed")
    ax.legend(fontsize=7)
    # 2) naive rule confusion by trip type
    ax = axes[1]
    df2 = df.copy()
    df2["rule"] = (df2["distance_m"] <= 50).astype(int)
    fp = df2[(df2["rule"] == 1) & (df2["should_trigger"] == 0)]
    tp = df2[(df2["rule"] == 1) & (df2["should_trigger"] == 1)]
    fp_by = fp["trip_type"].value_counts().reindex(["pass_by", "leave", "parked", "abort", "approach"]).fillna(0)
    tp_by = tp["trip_type"].value_counts().reindex(["pass_by", "leave", "parked", "abort", "approach"]).fillna(0)
    x = np.arange(len(fp_by))
    ax.bar(x - 0.2, tp_by.values, width=0.4, color="#16a34a", label="true positives")
    ax.bar(x + 0.2, fp_by.values, width=0.4, color="#dc2626", label="false positives")
    ax.set_xticks(x, [TYPE_LABELS[t].split(" (")[0] for t in fp_by.index], rotation=15, fontsize=8)
    ax.set_ylabel("GPS fixes inside 50 m")
    ax.set_title("Naive rule (distance ≤ 50 m)\nfalse triggers by trip type")
    ax.legend(fontsize=8)
    # 3) recall/precision of threshold sweep for naive rule
    ax = axes[2]
    radii = np.arange(10, 121, 5)
    prec, rec, f1 = [], [], []
    y = df["should_trigger"].values
    d = df["distance_m"].values
    for r in radii:
        pred = (d <= r).astype(int)
        tp_ = ((pred == 1) & (y == 1)).sum()
        fp_ = ((pred == 1) & (y == 0)).sum()
        fn_ = ((pred == 0) & (y == 1)).sum()
        p = tp_ / max(tp_ + fp_, 1)
        rc = tp_ / max(tp_ + fn_, 1)
        f = 2 * p * rc / max(p + rc, 1e-9)
        prec.append(p); rec.append(rc); f1.append(f)
    ax.plot(radii, prec, label="precision", color=PALETTE["secondary"])
    ax.plot(radii, rec, label="recall", color=PALETTE["success"])
    ax.plot(radii, f1, label="F1", color=PALETTE["accent"], lw=2.2)
    ax.axvline(50, color="#dc2626", ls="--", lw=1)
    ax.set_xlabel("Trigger radius (m)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Naive radius rule — threshold sweep")
    ax.legend(fontsize=8)
    fig.suptitle("Naive geofence baseline analysis", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / "eda_gps_rule_analysis.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    apply_plot_style()
    df = pd.read_csv(DATA_DIR / "gps_dataset.csv")
    plot_map(df)
    plot_example_time_series(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_rule_analysis(df)

    corr = {c: round(float(df[[c, "should_trigger"]].corr().iloc[0, 1]), 3) for c in FEATURE_COLS}
    stats = {
        "n_rows": int(len(df)),
        "n_trips": int(df["trip_id"].nunique()),
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
        "positive_rate": round(float(df["should_trigger"].mean()), 4),
        "per_type": {
            t: {
                "fixes": int(len(g)),
                "positives": int(g["should_trigger"].sum()),
                "min_distance_mean": round(float(g.groupby("trip_id")["distance_m"].min().mean()), 1),
                "speed_mean": round(float(g["speed_kmh"].mean()), 1),
            }
            for t, g in df.groupby("trip_type")
        },
        "correlation_with_target": dict(sorted(corr.items(), key=lambda kv: abs(kv[1]), reverse=True)),
        "naive_rule_50m_by_type": {
            t: {
                "fixes_in_50m": int((g["distance_m"] <= 50).sum()),
                "false_positives": int(((g["distance_m"] <= 50) & (g["should_trigger"] == 0)).sum()),
                "positives_in_50m": int(((g["distance_m"] <= 50) & (g["should_trigger"] == 1)).sum()),
            }
            for t, g in df.groupby("trip_type")
        },
    }
    save_json(METRICS_DIR / "gps_eda_stats.json", stats)
    df[FEATURE_COLS + ["should_trigger"]].describe().T.to_csv(TABLES_DIR / "gps_feature_describe.csv")
    print("GPS EDA complete. Top correlations:")
    print(json.dumps(dict(list(stats["correlation_with_target"].items())[:10]), indent=2))


if __name__ == "__main__":
    main()
