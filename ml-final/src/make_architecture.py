"""Draw the remade system architecture figure used in the report and slides."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common import FIG_DIR, apply_plot_style


def box(ax, x, y, w, h, title, subtitle="", fc="#e6fffb", ec="#0f766e", title_size=9.2, sub_size=7.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.12", linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#0f172a", zorder=3)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=sub_size, color="#334155", zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#0f172a", zorder=3)
    return (x, y, w, h)


def arrow(ax, p1, p2, color="#475569", lw=1.5, style="-|>"):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=12, linewidth=lw, color=color, zorder=1, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def main():
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(14.2, 8.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ax.text(50, 60.5, "Remade Smart Gate Architecture — ML Final", ha="center", va="center", fontsize=16, fontweight="bold", color="#0f172a")
    ax.text(50, 58.3, "IoT-Based Smart Gate Automation System Integrating Computer Vision and GPS Location  ·  Group IT1-2307",
            ha="center", va="center", fontsize=9.5, color="#64748b")

    # Lane labels
    ax.add_patch(FancyBboxPatch((1.5, 35.5), 97, 20.2, boxstyle="round,pad=0.02,rounding_size=0.3", fc="#f0fdfa", ec="#99f6e4", lw=1, zorder=0))
    ax.text(3.0, 54.2, "COMPUTER VISION LANE — Kazakhstani license plate recognition (ALPR)", fontsize=10, fontweight="bold", color="#0f766e")
    ax.add_patch(FancyBboxPatch((1.5, 4.0), 97, 29.5, boxstyle="round,pad=0.02,rounding_size=0.3", fc="#eff6ff", ec="#bfdbfe", lw=1, zorder=0))
    ax.text(3.0, 31.8, "GPS LOCATION LANE — ML geofence trigger", fontsize=10, fontweight="bold", color="#1d4ed8")

    # CV lane flow
    b_cam = box(ax, 3.0, 43.5, 14.5, 8.0, "Gate Camera", "Raspberry Pi / IP camera\nframe or uploaded image", fc="#ccfbf1", ec="#0f766e")
    b_back = box(ax, 20.0, 43.5, 13.5, 8.0, "FastAPI Backend", "/api/gate/test-image\n(JWT + household whitelist)", fc="#ffffff", ec="#0f766e")
    b_cv = box(ax, 36.0, 43.5, 13.5, 8.0, "CV Service", "FastAPI /recognize\nin-memory image", fc="#ffffff", ec="#0f766e")
    b_det = box(ax, 52.0, 43.5, 14.0, 8.0, "Plate Detector", "YOLOv9 ONNX (pretrained)\n+ OpenCV morphology fallback", fc="#ffffff", ec="#0f766e")
    b_rec = box(ax, 52.0, 36.8, 14.0, 5.6, "Character Recognition", "our CNN (PyTorch) / classical HOG+\nSVM·RF·KNN·LogReg experiments", fc="#fef3c7", ec="#d97706")
    b_parse = box(ax, 69.0, 36.8, 14.0, 14.7, "KZ Grammar + Access", "KZPlateParser (2012+, pre-2012,\nregion codes, OCR fixes)\n+\nSmartGateController whitelist\n→ relay signal 1 / 0", fc="#ffffff", ec="#0f766e")
    b_log_cv = box(ax, 86.0, 43.5, 11.5, 8.0, "Access Logs", "cv_camera event\n+ PostgreSQL", fc="#ffffff", ec="#0f766e")
    b_db = box(ax, 86.0, 36.8, 11.5, 5.6, "React UI", "plates · logs · /test page", fc="#ffffff", ec="#0f766e")

    arrow(ax, (17.5, 47.5), (20.0, 47.5))
    arrow(ax, (33.5, 47.5), (36.0, 47.5))
    arrow(ax, (49.5, 47.5), (52.0, 47.5))
    arrow(ax, (59.0, 43.5), (59.0, 42.4))
    arrow(ax, (66.0, 39.6), (69.0, 42.0))
    arrow(ax, (83.0, 47.5), (86.0, 47.5))
    ax.text(72.0, 33.3, "ML Final contribution: trained & evaluated models in ml-final/", fontsize=8.2, style="italic", color="#b45309", ha="center")

    # GPS lane flow
    b_gps = box(ax, 3.0, 16.0, 14.5, 9.0, "Vehicle GPS", "1 Hz fixes (lat, lon, speed,\nheading, accuracy)\nhistory buffer", fc="#dbeafe", ec="#1d4ed8")
    b_ep = box(ax, 20.0, 16.0, 13.5, 9.0, "FastAPI Backend", "POST /api/gate/gps-event\n(pure-Python inference)", fc="#ffffff", ec="#1d4ed8")
    b_feat = box(ax, 36.0, 16.0, 15.5, 9.0, "Feature Engineering", "causal 22 features:\ndistance · heading alignment ·\nclosing speed · 5-fix slope ·\ndwell time · accuracy · gap", fc="#ffffff", ec="#1d4ed8")
    b_mlp = box(ax, 54.5, 16.0, 14.5, 9.0, "GPS-MLP (22→64→32→1)", "trained on 420 synthetic trips\noptimizer × LR study\nthreshold tuned on validation", fc="#fef3c7", ec="#d97706")
    b_dec = box(ax, 72.0, 16.0, 12.0, 9.0, "Trigger Decision", "p ≥ threshold ?\nOPEN_GATE / KEEP_CLOSED\nrelay_signal 1 / 0", fc="#ffffff", ec="#1d4ed8")
    b_log_gps = box(ax, 87.0, 16.0, 10.5, 9.0, "Gate + Logs", "gate_status=open\nAccessLog\ngps_geofence", fc="#ffffff", ec="#1d4ed8")

    arrow(ax, (17.5, 20.5), (20.0, 20.5))
    arrow(ax, (33.5, 20.5), (36.0, 20.5))
    arrow(ax, (51.5, 20.5), (54.5, 20.5))
    arrow(ax, (69.0, 20.5), (72.0, 20.5))
    arrow(ax, (84.0, 20.5), (87.0, 20.5))

    # Shared datastore / frontend
    b_pg = box(ax, 64.0, 4.6, 34.0, 6.8, "PostgreSQL + React Dashboard",
               "households · users · license_plates · access_logs\n(manual_button / cv_camera / gps_geofence)", fc="#f8fafc", ec="#64748b", sub_size=7.0)
    arrow(ax, (91.0, 16.0), (88.0, 11.4), color="#64748b", style="<|-|>")
    ax.text(50, 2.0, "Reproducible pipeline: ml-final/run_all.sh  →  EDA figures · 6+ model families · optimizer/LR grids · metrics · report · docx · pptx",
            ha="center", va="center", fontsize=8.3, color="#475569")

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "architecture.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
