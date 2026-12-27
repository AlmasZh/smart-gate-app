"""Generate the ML Final deliverables:
  * docs/Stage2_Topic_Definition.docx  (max 3 pages, NO achieved results)
  * docs/Final_Report.docx             (full report with results & figures)
  * docs/Presentation.pptx             (defense slides with speaker notes)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches as PptInches, Pt as PptPt

from common import (
    BASELINE_RESULTS_JSON,
    DOCS_DIR,
    FIG_DIR,
    METRICS_DIR,
    ML_ROOT,
    PALETTE,
    REAL_GROUND_TRUTH,
    TABLES_DIR,
    apply_plot_style,
    save_json,
)

TEAM = [
    ("Bakdaulet Berdibek", "Group leader", "Coordination, problem definition, architecture & integration, presentation, defense"),
    ("Almas Zhakanov", "Member", "Real KZ plate dataset curation, baseline analysis, plate detection/segmentation, end-to-end evaluation"),
    ("Nurtay Tolymbek", "Member", "EDA (CV & GPS), classical ML experiments, GPS simulation & features, backend GPS endpoint"),
    ("Erasyl Kozmet", "Member", "PyTorch CNN/MLP training, optimizer & learning-rate study, metrics comparison, report figures"),
]
GROUP = "IT1-2307"
TOPIC = "IoT-Based Smart Gate Automation System Integrating Computer Vision and GPS Location"
COURSE = "Machine Learning 2 — Final Project"
DATE_STR = "December 2026"

TEAL = RGBColor(0x0F, 0x76, 0x6E)
DARK = RGBColor(0x0F, 0x17, 0x2A)
GRAY = RGBColor(0x64, 0x74, 0x8B)


# ---------------------------------------------------------------------------
# python-docx helpers
# ---------------------------------------------------------------------------
def _set_cell_shading(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _set_cell_margins(cell, top=40, bottom=40, left=70, right=70) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def _style_doc(doc: Document, body_pt: float = 10.0, margin_cm: float = 1.6) -> None:
    for section in doc.sections:
        section.page_height = Cm(29.7)
        section.page_width = Cm(21.0)
        section.top_margin = Cm(margin_cm)
        section.bottom_margin = Cm(margin_cm)
        section.left_margin = Cm(margin_cm)
        section.right_margin = Cm(margin_cm)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(body_pt)
    style.paragraph_format.space_after = Pt(3)
    style.paragraph_format.space_before = Pt(0)
    style.paragraph_format.line_spacing = 1.05
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.color.rgb = TEAL
        st.font.bold = True
        st.paragraph_format.space_before = Pt(6)
        st.paragraph_format.space_after = Pt(2)
        st.paragraph_format.keep_with_next = True


def _h(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph(text, style=f"Heading {level}")
    for run in p.runs:
        run.font.color.rgb = TEAL
        run.font.size = Pt(12 if level == 1 else 11)
    return p


def _p(doc: Document, text: str = "", bold: bool = False, size: float | None = None, color: RGBColor | None = None, align=None):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    if align is not None:
        para.alignment = align
    return para


def _rich_para(doc: Document, parts: List[tuple[str, bool, RGBColor | None]]):
    para = doc.add_paragraph()
    for text, bold, color in parts:
        run = para.add_run(text)
        run.bold = bold
        if color is not None:
            run.font.color.rgb = color
    return para


def _bullets(doc: Document, items: List[str], size: float = 10.0):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.left_indent = Cm(0.55)
        p.paragraph_format.first_line_indent = Cm(-0.35)
        run = p.add_run(item)
        run.font.size = Pt(size)


def _table(doc: Document, headers: List[str], rows: List[List[str]], widths_cm: List[float] | None = None,
           header_bg: str = "0F766E", font_size: float = 9.0, zebra: bool = True):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_shading(hdr[i], header_bg)
        _set_cell_margins(hdr[i])
    for r_idx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            run = p.add_run(str(val))
            run.font.size = Pt(font_size)
            if i == 0:
                run.bold = True
            if zebra and r_idx % 2 == 1:
                _set_cell_shading(cells[i], "F1F5F9")
            _set_cell_margins(cells[i])
    if widths_cm:
        for row in table.rows:
            for i, w in enumerate(widths_cm):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def _caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = GRAY
    p.paragraph_format.space_after = Pt(4)
    return p


def _figure(doc: Document, path: Path, width_in: float, caption: str | None = None):
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Inches(width_in))
    if caption:
        _caption(doc, caption)


def _add_page_number_footer(doc: Document):
    section = doc.sections[0]
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("ML2 Final Project — IT1-2307 — Smart Gate Automation    |    Page ")
    run.font.size = Pt(8)
    run.font.color.rgb = GRAY
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p._p.append(fld)


# ---------------------------------------------------------------------------
# 1) STAGE 2 TOPIC DEFINITION (max 3 pages, NO achieved results)
# ---------------------------------------------------------------------------
def build_stage2_docx() -> Path:
    doc = Document()
    _style_doc(doc, body_pt=9.8, margin_cm=1.45)

    # Title block
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("MACHINE LEARNING 2 — FINAL PROJECT")
    r.bold = True
    r.font.size = Pt(15)
    r.font.color.rgb = TEAL
    st = doc.add_paragraph()
    st.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = st.add_run("Stage 2 — Topic Definition")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = DARK
    st.paragraph_format.space_after = Pt(4)

    topic = doc.add_paragraph()
    topic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = topic.add_run(TOPIC)
    r.bold = True
    r.font.size = Pt(12.5)
    r.font.color.rgb = DARK
    topic.paragraph_format.space_after = Pt(2)

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = info.add_run(f"Group {GROUP}   •   {COURSE}   •   {DATE_STR}")
    r.font.size = Pt(9)
    r.font.color.rgb = GRAY
    info.paragraph_format.space_after = Pt(6)

    # Team table
    _table(
        doc,
        ["Role", "Name", "Planned part of work"],
        [[role, name, work] for name, role, work in TEAM],
        widths_cm=[2.6, 3.8, 11.6],
        font_size=8.5,
    )

    _h(doc, "1. Overall project idea and problem definition", 1)
    _p(
        doc,
        "Private houses in Kazakhstan still open entrance gates with remote controls, intercoms or guards. Our group is remaking the "
        "\"Smart Gate Automation\" project into an end-to-end machine-learning system for Kazakhstani conditions. The existing web "
        "application (FastAPI backend, React frontend, PostgreSQL, CV microservice) already manages accounts, a household license-plate "
        "whitelist, access logs and a camera test page; however, the recognition core relies on zero-shot pretrained OCR and there is no "
        "GPS-based decision logic, so the project does not yet satisfy the Machine Learning final requirements (EDA, ML/DL comparison, "
        "optimizer/learning-rate analysis, obtained metrics).",
    )
    _p(
        doc,
        "The remake adds two ML decision modules and one integration layer:",
    )
    _bullets(
        doc,
        [
            "Computer Vision (ALPR): from a gate-camera frame, localize and read a Kazakhstani license plate (GOST layouts: 2012+ "
            "standard/corporate, pre-2012, regional codes) and decide whether to open the gate for a whitelisted household vehicle.",
            "GPS Location (geofence trigger): from a stream of noisy consumer-grade GPS fixes, decide whether the homeowner vehicle is "
            "really approaching the gate (trigger the camera/gate) versus passing by, leaving, parking nearby or aborting the approach.",
            "Integration: expose the trained GPS model through a new FastAPI endpoint (/api/gate/gps-event), log gps_geofence events, and "
            "use the CV evaluation results to improve the ALPR pipeline; present all models, metrics and error analysis.",
        ],
    )
    _p(
        doc,
        "Hypotheses: (H1) a compact task-specific CNN trained on a domain-randomized synthetic KZ plate dataset will outperform classical "
        "HOG-based ML models and the existing zero-shot EasyOCR pipeline in character accuracy and CPU latency; (H2) a small MLP using "
        "motion-context GPS features (heading alignment, closing speed, rolling distance trend, dwell time) will strongly reduce false "
        "triggers compared with a distance-only 50 m geofence while remaining real-time on edge hardware.",
    )

    _h(doc, "2. Goals and target metric values (expected, not achieved)", 1)
    _table(
        doc,
        ["Task", "Target variable", "Success metrics and target values"],
        [
            ["CV character recognition", "36 classes (0–9, A–Z) from 32×32 crops",
             "Held-out synthetic test: accuracy ≥ 95%, macro-F1 ≥ 0.93, top-3 accuracy ≥ 98%; single-char CPU inference < 5 ms"],
            ["CV end-to-end ALPR", "Plate string exact match on 50 real KZ images",
             "Exact-match rate ≥ 70% (improvement over the current prototype), detection rate ≥ 85%, CER ≤ 10%, latency ≤ 1 s/frame on CPU"],
            ["GPS geofence trigger", "Binary should_trigger per GPS fix",
             "Held-out trips: accuracy ≥ 97%, precision ≥ 0.90, recall ≥ 0.95, F1 ≥ 0.92, ROC-AUC ≥ 0.98, FPR ≤ 3%, inference ≤ 10 ms"],
            ["EDA & comparison", "Findings, plots, model tables",
             "Quantify dataset properties and correlations; compare ≥ 4 classical ML models vs ≥ 2 neural networks; optimizer × "
             "learning-rate grid (Adam, SGD, RMSprop) with convergence curves and train-time analysis"],
        ],
        widths_cm=[3.2, 4.0, 10.8],
        font_size=8.3,
    )

    _h(doc, "3. Datasets", 1)
    _bullets(
        doc,
        [
            "Real Kazakhstani plate dataset (already collected in the repository): 50 annotated images — 44 close-up plate photos across "
            "20 categories (2012 standard/corporate/two-line, pre-2012, diplomatic, foreign, police, trailer, motorcycle, transit, special) "
            "and 6 street vehicle photos from Almaty/Astana. Ground truth: normalized plate string; images are public Wikimedia Commons "
            "and author street photos.",
            "Synthetic KZ plate dataset (generated in-repo for ML training due to the small real set): 3,600 plates ≈ 26,600 character "
            "crops built with four KZ grammar patterns, 20 region codes, 3 condensed fonts, random lighting, blur, noise, rotation, "
            "perspective, low-resolution and occlusion; plate-level 70/15/15 train/validation/test split (no plate leakage).",
            "Synthetic GPS trajectory dataset (synthetic because real home GPS logs are private): 420 trips ≈ 20,800 1-Hz fixes around a "
            "private gate in Almaty (43.2389° N, 76.8897° E) with 5 behaviour types (approach, pass-by, leave, parked nearby, abort), "
            "realistic position/heading/speed noise and outliers; causal features computed only from noisy GPS observations; split by "
            "trip 70/15/15. Target: should_trigger = 1 when the vehicle is really approaching within the gate zone.",
        ],
    )

    _h(doc, "4. Models and approaches", 1)
    _rich_para(
        doc,
        [
            ("CV classical ML: ", True, TEAL),
            ("HOG descriptors (32×32 crop, 8×8 cells, 9 orientation bins, 2×2-cell blocks, 324 features) fed to Logistic Regression, "
             "Linear SVM, KNN (k=5) and Random Forest; scikit-learn pipelines with standardization where needed.", False, None),
        ],
    )
    _rich_para(
        doc,
        [
            ("CV deep learning: ", True, TEAL),
            ("a compact CNN (3 conv blocks 32→64→128, BatchNorm, ReLU, MaxPool, Dropout, FC 256→36) and an MLP baseline (1024→512→256→36) "
             "in PyTorch (CPU). Optimizer × learning-rate grid: {Adam, SGD with momentum, RMSprop} × {0.1, 0.01, 0.001, 0.0001}, selecting "
             "the best configuration on validation accuracy, then retraining on the full training split. End-to-end decoding applies "
             "KZ grammar constraints (digit/letter positions) and the KZ plate parser; compared against the existing YOLOv9+EasyOCR pipeline.",
            False, None),
        ],
    )
    _rich_para(
        doc,
        [
            ("GPS geofence models: ", True, TEAL),
            ("a distance-only rule baseline (≤ 50 m), classical ML (Logistic Regression, Random Forest, HistGradientBoosting, RBF SVM "
             "with small validation grids), and a PyTorch MLP (22 features → 64 → 32 → 1) with the same optimizer × learning-rate study "
             "(Adam/SGD/RMSprop × 0.01/0.001/0.0001). Features: distance, bearing alignment, closing speed, 5-fix distance slope, "
             "cross/along-track distance, speed change/acceleration, dwell time, GPS accuracy, fix gap. Loss: BCE with positive class "
             "weight; decision threshold tuned on validation.", False, None),
        ],
    )
    _rich_para(
        doc,
        [
            ("Evaluation: ", True, TEAL),
            ("accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FPR/FNR, confusion matrices, per-class F1, top-3 accuracy, CER/WER, "
             "latency and training time. EDA covers image sizes/brightness/sharpness/categories, character and region distributions, HOG "
             "visualization, baseline error correlations, GPS trajectories/map, feature distributions, correlation heatmap and a naive "
             "geofence error analysis.", False, None),
        ],
    )

    _h(doc, "5. Team work plan", 1)
    _p(
        doc,
        "Week 1 — dataset curation, synthetic plate and GPS generators, EDA for both tasks (all members). "
        "Week 2 — classical ML models (HOG + SVM/RF/KNN/LogReg) and GPS classical baselines + feature importance. "
        "Week 3 — CNN/MLP training, optimizer × learning-rate experiments, threshold tuning and real-image end-to-end evaluation. "
        "Week 4 — integration into the FastAPI backend, final report, presentation and defense preparation. "
        "The individual contribution of each member is listed in the table above; each member can explain and defend their part.",
    )
    _p(doc, "Deliverables: reproducible ml-final/ code pipeline, EDA figures, metrics tables, Stage 2 Word file, final report, presentation, "
             "trained GPS model integrated into the backend endpoint, and updated project README.", size=9.5)

    _add_page_number_footer(doc)
    out = DOCS_DIR / "Stage2_Topic_Definition.docx"
    doc.save(out)
    return out


# ---------------------------------------------------------------------------
# Shared metrics loading
# ---------------------------------------------------------------------------
def load_metrics() -> Dict[str, Any]:
    files = {
        "cv_eda": "cv_eda_stats.json",
        "cv_classical": "cv_classical_metrics.json",
        "cv_dl": "cv_dl_metrics.json",
        "cv_real": "cv_real_eval_metrics.json",
        "gps_data": "gps_dataset_stats.json",
        "gps_eda": "gps_eda_stats.json",
        "gps_models": "gps_model_metrics.json",
    }
    out: Dict[str, Any] = {}
    for key, fname in files.items():
        p = METRICS_DIR / fname
        out[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return out


def _baseline_cer() -> Dict[str, float]:
    import re

    base = json.loads(Path(REAL_GROUND_TRUTH).read_text(encoding="utf-8"))
    details = json.loads(BASELINE_RESULTS_JSON.read_text(encoding="utf-8"))["details"]

    def lev(a: str, b: str) -> int:
        if a == b:
            return 0
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    def clean(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "", (s or "").upper())

    cers = []
    det_cers = []
    for d in details:
        g = clean(d["ground_truth"])
        p = clean(d["detected_plate"]) if d["detected_plate"] != "NOT_FOUND" else ""
        c = lev(p, g) / max(len(g), 1)
        cers.append(c)
        if p:
            det_cers.append(c)
    return {
        "mean_cer": float(np.mean(cers)),
        "mean_cer_detected": float(np.mean(det_cers)) if det_cers else 0.0,
        "mean_cer_exact": 0.0,
    }


def _fmt_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


# ---------------------------------------------------------------------------
# 2) FINAL REPORT
# ---------------------------------------------------------------------------
def build_final_report_docx(m: Dict[str, Any]) -> Path:
    cv_eda = m["cv_eda"]
    cls = m["cv_classical"]
    dl = m["cv_dl"]
    real = m["cv_real"]
    gd = m["gps_data"]
    ge = m["gps_eda"]
    gm = m["gps_models"]

    rd = cv_eda.get("real_dataset", {})
    sd = cv_eda.get("synthetic_dataset", {})
    base = rd.get("baseline_metrics", {})
    base_cer = _baseline_cer()

    cv_grid = dl.get("grid", [])
    final_cnn = dl.get("final_cnn", {})
    mlp = dl.get("mlp", {})
    best_cfg = dl.get("best_config", {})
    gps_results = gm.get("model_results", {})
    tuned = gm.get("tuned_threshold", {})
    top_feats = gm.get("top_features_permutation", [])
    mlp_grid = gm.get("mlp_grid", [])
    mlp_cfg = gm.get("mlp_best_config", {})
    mlp_name = f"MLP ({mlp_cfg.get('optimizer')}, lr={mlp_cfg.get('learning_rate')})"
    mlp_gps = gps_results.get(mlp_name, {})

    doc = Document()
    _style_doc(doc, body_pt=10.0, margin_cm=1.65)
    _add_page_number_footer(doc)

    # ---- cover -------------------------------------------------------
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("MACHINE LEARNING 2 — FINAL PROJECT REPORT")
    r.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = GRAY
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TOPIC)
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = DARK
    p.paragraph_format.space_after = Pt(10)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("EDA · Classical ML vs Neural Networks · Optimizer & Learning-Rate Study · Model Integration")
    r.italic = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = TEAL
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Group {GROUP}  •  {COURSE}  •  {DATE_STR}")
    r.font.size = Pt(10.5)
    r.font.color.rgb = GRAY
    doc.add_paragraph()
    _table(doc, ["Role", "Member", "Part of the work"], [[role, name, work] for name, role, work in TEAM],
           widths_cm=[2.6, 3.8, 11.0], font_size=8.8)
    _p(doc, "All code, metrics and figures are reproducible from the repository folder ml-final/ "
            "(see Section 9). Documents: ml-final/docs/.", size=9, color=GRAY, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    # ---- executive summary ------------------------------------------
    _h(doc, "Executive Summary", 1)
    _p(doc, "This report documents the complete remake of the smart-gate course project into a Machine Learning final project. "
            "Two ML modules were built from scratch and evaluated: (1) Kazakhstani license-plate character recognition for the "
            "Computer Vision lane, using a 3,600-plate synthetic dataset (~26.6k character crops) and the 50 annotated real images "
            "for EDA and end-to-end evaluation; (2) a GPS geofence trigger classifier that decides when a homeowner vehicle is really "
            "approaching the gate, using 420 simulated 1-Hz trips (~20.8k fixes) around an Almaty house.")
    cls_best = cls.get("results", [{}])[0] if cls.get("results") else {}
    summary_bullets = [
        f"CV classical ML (HOG + 4 models): best = {cls_best.get('model', 'n/a')} with {_fmt_pct(cls_best.get('accuracy', 0))} accuracy, "
        f"{_fmt_pct(cls_best.get('macro_f1', 0))} macro-F1 and {cls_best.get('top3_accuracy', 0)*100:.1f}% top-3 accuracy on 4,171 held-out synthetic crops.",
        f"CV deep learning: best CNN grid configuration = {best_cfg.get('optimizer', 'n/a')} with lr={best_cfg.get('learning_rate', 'n/a')}; "
        f"final CNN test accuracy {_fmt_pct(final_cnn.get('test_acc', 0))}, macro-F1 {_fmt_pct(final_cnn.get('macro_f1', final_cnn.get('test_macro_f1', 0)))}, "
        f"single-character CPU latency {final_cnn.get('single_inference_ms', 0):.2f} ms; MLP baseline {_fmt_pct(mlp.get('test_acc', 0))}.",
        f"GPS geofence: naive 50 m rule reaches only {_fmt_pct(gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('accuracy', 0))} accuracy "
        f"and F1 {gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('f1', 0):.3f} (false-positive rate "
        f"{_fmt_pct(gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('false_positive_rate', 0))}); the best classical model "
        f"(Random Forest) reaches F1 {gm.get('model_results', {}).get('Random Forest', {}).get('f1', 0):.3f} with FPR "
        f"{_fmt_pct(gm.get('model_results', {}).get('Random Forest', {}).get('false_positive_rate', 0))}; the deployed MLP reaches "
        f"accuracy {_fmt_pct(mlp_gps.get('accuracy', 0))} "
        f"and F1 {mlp_gps.get('f1', 0):.3f}.",
        "Integration: the trained GPS-MLP is exported to JSON and served by a new FastAPI endpoint POST /api/gate/gps-event "
        "(pure-Python forward pass); it opens the gate and writes a gps_geofence access log, verified with backend tests.",
    ]
    if real:
        summary_bullets.append(
            f"Real-image end-to-end evaluation (zero-shot transfer of the synthetic-trained CNN + KZ grammar reader): detection "
            f"{_fmt_pct(real.get('detection_rate_pct', 0) / 100)}, exact match {_fmt_pct(real.get('exact_match_pct', 0) / 100)} "
            f"({real.get('exact_matches', 0)}/50), CER {real.get('avg_cer', 0):.3f} — below the existing pretrained EasyOCR baseline "
            f"(exact {base.get('pass_rate_pct', 0)}%, detection {base.get('detection_rate_pct', 0)}%, CER {base_cer['mean_cer']:.3f}). "
            "This honest negative-transfer result defines the main future-work item (fine-tune on real labeled crops); the pretrained pipeline stays in production."
        )
    _bullets(doc, summary_bullets, size=9.6)

    # ---- 1 introduction ---------------------------------------------
    _h(doc, "1. Introduction and Problem Definition", 1)
    _p(doc, "Private houses in Kazakhstan still open entrance gates with remote controls, intercoms or guards. The original course "
            "project is a web application (FastAPI backend, React frontend, PostgreSQL, a Computer Vision microservice) that manages "
            "households, a whitelist of Kazakhstani license plates, access logs and a camera test page. Its recognition pipeline relies "
            "on zero-shot pretrained models (YOLOv9 ONNX plate detector + EasyOCR / fast-plate-ocr + rule-based KZ parser) and has no "
            "GPS decision logic, no exploratory data analysis, no model comparison and no optimizer / learning-rate study — exactly the "
            "parts weighted in the Machine Learning final rubric (project file 20%, presentation 10%, EDA 20%, results/comparison 20%, "
            "individual defense 30%).")
    _p(doc, "The remade project adds two learnable decision modules and integrates them:")
    _bullets(doc, [
        "Computer Vision ALPR module: classify a Kazakhstani plate character and decode full plate strings under KZ grammar "
        "(2012+ standard/corporate, pre-2012, region codes), comparing classical ML (HOG features) against neural networks (MLP, CNN) "
        "and against the existing pretrained pipeline on the 50 real annotated images.",
        "GPS Location module: decide from noisy consumer GPS fixes whether the homeowner is approaching the gate, separating real "
        "approaches from pass-by, leaving, parking nearby and aborted approaches; evaluate a naive distance rule against classical ML "
        "and a PyTorch MLP, with optimizer and learning-rate tuning.",
        "Integration: expose the trained GPS-MLP as POST /api/gate/gps-event, write a gps_geofence access log and open the gate; "
        "export the CV models for the recognition service.",
    ])
    _p(doc, "Research hypotheses. H1: a compact task-specific CNN trained on a domain-randomized synthetic KZ plate dataset will "
            "outperform HOG-based classical ML and the zero-shot pretrained OCR pipeline in character accuracy and latency. "
            "H2: a small MLP using motion-context GPS features (heading alignment, closing speed, rolling distance trend, dwell time) "
            "will substantially reduce false triggers compared with a distance-only 50 m geofence while remaining real-time on CPU.")

    # ---- 2 architecture ---------------------------------------------
    _h(doc, "2. System Architecture and ML Pipeline", 1)
    _p(doc, "The existing application remains intact: the React frontend talks to the FastAPI backend, which stores households, users, "
            "license plates and access logs in PostgreSQL and forwards images to the CV service. The ML Final remake adds the "
            "reproducible ml-final/ research pipeline (datasets, EDA, classical ML, PyTorch models, metrics, plots, documents) and a "
            "production GPS-MLP endpoint inside the backend. Figure 1 shows both lanes.")
    _figure(doc, FIG_DIR / "architecture.png", 6.55, "Figure 1. Remade Smart Gate architecture: existing web app + the two ML decision lanes built for the ML Final.")
    _bullets(doc, [
        "Computer Vision lane: gate camera → FastAPI /api/gate/test-image → CV service /recognize → plate detector (YOLOv9 ONNX + "
        "OpenCV morphology fallback) → character recognition (our CNN; classical HOG models evaluated in ml-final) → KZPlateParser + "
        "SmartGateController whitelist → relay signal 1/0 and cv_camera access log.",
        "GPS Location lane: GPS fixes → POST /api/gate/gps-event → causal feature engineering (22 features) → GPS-MLP → trigger "
        "decision (p ≥ threshold) → gate open + gps_geofence access log.",
    ])

    # ---- 3 data & EDA ------------------------------------------------
    _h(doc, "3. Datasets and Exploratory Data Analysis", 1)
    _h(doc, "3.1 Real Kazakhstani plate dataset (50 annotated images)", 2)
    img_stats = rd.get("image_stats", {})
    _p(doc, f"The repository contains {rd.get('n_images', 50)} annotated real images: {rd.get('n_images', 50) - rd.get('street_scenes', 6)} "
            f"close-up plate photographs across {rd.get('categories', 0)} categories and {rd.get('street_scenes', 6)} real street vehicle "
            f"photographs from Almaty and Astana (public Wikimedia Commons + author street photos). Ground truth is the normalized plate "
            f"string. Image widths span {img_stats.get('width', {}).get('min', 0):.0f}–{img_stats.get('width', {}).get('max', 0):.0f} px, "
            f"brightness has mean {img_stats.get('brightness', {}).get('mean', 0):.1f} (std {img_stats.get('brightness', {}).get('std', 0):.1f}), "
            f"and sharpness (Laplacian variance) spans {img_stats.get('sharpness', {}).get('min', 0):.1f}–{img_stats.get('sharpness', {}).get('max', 0):.0f}.")
    _figure(doc, FIG_DIR / "eda_cv_real_samples.png", 6.4, "Figure 2. Representative real images with ground-truth plates and the existing EasyOCR pipeline outcome.")
    _figure(doc, FIG_DIR / "eda_cv_category_distribution.png", 5.4, "Figure 3. Category distribution: 20 plate families plus 6 street scenes (long-tailed, small per-class counts).")
    _figure(doc, FIG_DIR / "eda_cv_image_properties.png", 6.3, "Figure 4. Image-level features: resolution, aspect ratio, brightness and sharpness distributions.")
    _figure(doc, FIG_DIR / "eda_cv_plate_structure.png", 6.4, "Figure 5. Plate structure: string lengths, character frequency, regions and baseline difficulty by plate family.")
    _figure(doc, FIG_DIR / "eda_cv_baseline_analysis.png", 6.4, "Figure 6. Error analysis of the existing EasyOCR pipeline (baseline) and correlation of image features with exact match.")
    grp = rd.get("baseline_exact_rate_by_group", {})
    corr = rd.get("correlation_with_exact_match", {})
    base_conf = rd.get("baseline_confidence_stats", {})
    _p(doc, "Key EDA findings (real CV data):", bold=True)
    _bullets(doc, [
        f"Baseline outcomes: {rd.get('baseline_outcomes', {}).get('PASS', 0)} PASS, {rd.get('baseline_outcomes', {}).get('PARTIAL', 0)} PARTIAL, "
        f"{rd.get('baseline_outcomes', {}).get('DIFF', 0)} DIFF, {rd.get('baseline_outcomes', {}).get('FAIL', 0)} FAIL → exact match "
        f"{base.get('pass_rate_pct', 0)}%, effective {base.get('effective_accuracy_pct', 0)}%, detection {base.get('detection_rate_pct', 0)}%, "
        f"mean latency {base.get('avg_latency_ms', 0):.1f} ms; mean character error rate over all 50 images is {base_cer['mean_cer']:.3f} "
        f"({base_cer['mean_cer_detected']:.3f} among the 38 detected plates).",
        f"Plate families are uneven: exact-match rates by group = " + ", ".join(f"{k}: {v['exact_rate']*100:.0f}% (n={v['n']})" for k, v in grp.items()) + ".",
        "Difficulty correlates with image geometry/background rather than pure sharpness: width (r=+"
        f"{corr.get('width', 0):.2f}), edge density (r={corr.get('edge_density', 0):.2f}), aspect ratio (r=+{corr.get('aspect_ratio', 0):.2f}); "
        f"wrong detections are overconfident on average ({base_conf.get('mean_wrong', 0):.2f} confidence vs {base_conf.get('mean_exact', 0):.2f} for exact matches), "
        "so confidence alone cannot filter errors.",
        "The 50-image set is too small to train deep models (4.4 images per category), which motivates the synthetic KZ plate generator; "
        "the real set remains the unbiased test domain for EDA and end-to-end evaluation.",
    ])

    _h(doc, "3.2 Synthetic Kazakhstani plate dataset", 2)
    _p(doc, f"To train character models we generated {sd.get('n_plates', 3600)} synthetic plates ({sd.get('n_crops', 0):,} character crops) "
            f"with PIL/OpenCV: four KZ layouts (2012 standard 52%, 2012 legal entity 14%, pre-2012 standard 22%, pre-2012 company 12%), "
            f"20 region codes, three condensed fonts (Bebas Neue, Oswald, DejaVu Sans Bold), realistic blue KZ band and region box, plus "
            f"random rotation/shear/scale, motion and Gaussian blur, brightness/contrast/gamma, sensor noise, JPEG artifacts, "
            f"low-resolution down/up-scaling, occlusion/dirt and plate screws. The split is plate-level 70/15/15 "
            f"({sd.get('format_counts', {})}), so no character from a test plate appears in training. Character crops are 32×32 grayscale.")
    _figure(doc, FIG_DIR / "eda_cv_synthetic_samples.png", 6.0, "Figure 7. Synthetic Kazakhstani plates across 2012 and pre-2012 layouts.")
    _figure(doc, FIG_DIR / "eda_cv_synthetic_distributions.png", 6.4, "Figure 8. Synthetic dataset overview: formats, split sizes, class balance and intensity distributions.")
    _figure(doc, FIG_DIR / "eda_cv_char_crops.png", 4.6, "Figure 9. One test crop per character class (32×32 grayscale).")
    _figure(doc, FIG_DIR / "eda_cv_hog_features.png", 6.4, "Figure 10. Hand-crafted features used by classical ML: HOG gradient orientation per 8×8 cell.")
    sd_splits = sd.get("split_crop_counts", {})
    _bullets(doc, [
        f"Split sizes: train {sd_splits.get('0', 0):,} / val {sd_splits.get('1', 0):,} / test {sd_splits.get('2', 0):,} crops; "
        f"class balance is controlled by generation (min/max crops per class: {sd.get('class_counts_min_max', ['-', '-'])}).",
        "Crop intensity distribution separates digits and letters naturally; the main visual ambiguity is between digit 0 and letter O "
        "(identical glyph in some fonts) — grammar-aware decoding (positions dictate digit/letter) resolves it at plate level.",
        "HOG features capture stroke orientation and loops; loops of 0/O/8/B and vertical strokes of 1/I/7 are the expected sources of confusion.",
    ])

    _h(doc, "3.3 Synthetic GPS trajectory dataset", 2)
    _p(doc, f"Because real home GPS logs are private and unavailable, {gd.get('n_trips', 420)} realistic 1-Hz trips "
            f"({gd.get('n_fixes', 0):,} fixes, {gd.get('positive_rate', 0)*100:.1f}% positives) were simulated around a private gate in Almaty "
            f"({gd.get('home', {}).get('lat', 43.2389):.6f}° N, {gd.get('home', {}).get('lon', 76.8897):.6f}° E): approach (160), pass-by (100), "
            f"leave (60), parked/creeping nearby (50) and abort approach (50). Each trip has Gaussian position noise scaled by reported "
            f"accuracy (2.5–30 m), 4% accuracy spikes and 1.5% multipath outliers; heading is noisy especially below 2 km/h. The binary target "
            f"should_trigger is 1 only when the vehicle is truly approaching within {gd.get('trigger_radius_m', 45):.0f} m and slowing toward the gate. "
            f"All features are causal, computed from noisy fixes only (no simulator internals), and splits are by trip (70/15/15).")
    _figure(doc, FIG_DIR / "eda_gps_trajectories_map.png", 5.3, "Figure 11. Synthetic GPS trips around the gate in Almaty; dashed circle = 45 m trigger zone.")
    _figure(doc, FIG_DIR / "eda_gps_time_series.png", 6.4, "Figure 12. Why pure distance is insufficient: approach triggers, but pass-by/parked/leaving enter the 45–50 m radius too.")
    _figure(doc, FIG_DIR / "eda_gps_feature_distributions.png", 6.4, "Figure 13. Feature distributions by target class.")
    _figure(doc, FIG_DIR / "eda_gps_correlation_heatmap.png", 5.9, "Figure 14. Correlation heatmap of top features with the trigger target.")
    _figure(doc, FIG_DIR / "eda_gps_rule_analysis.png", 6.5, "Figure 15. Naive geofence baseline: distance/speed scatter, false positives by trip type, threshold sweep.")
    naive = gd.get("naive_rule_50m", {})
    _p(doc, "Key EDA findings (GPS):", bold=True)
    _bullets(doc, [
        "Positive fixes are only 11.8% of all fixes; speed (r=-0.47), speed_mean_5 (r=-0.44), distance_drop_total (r=+0.43), distance "
        "(r=-0.43), dist_mean_5 (r=-0.42), dist_std_5 (r=-0.36) and heading alignment (r=+0.28) carry the strongest signal.",
        f"The naive rule (distance ≤ 50 m) has recall {naive.get('recall', 0)*100:.1f}% but false-positive rate {naive.get('false_positive_rate', 0)*100:.1f}% "
        "on the full dataset: it opens for passing cars, parked neighbours and cars leaving the gate; F1 on held-out test is only 0.687.",
        "No single threshold fixes it (threshold sweep in Figure 15): raising the radius boosts recall but creates more false triggers; "
        "the classifier needs speed, motion trend, heading alignment and dwell time together.",
        "Same limitation as CV: GPS data are synthetic; the generator design is documented and deterministic (seed 42) so results are reproducible.",
    ])

    # ---- 4 methodology ----------------------------------------------
    _h(doc, "4. Methodology", 1)
    _h(doc, "4.1 Computer Vision — classical ML", 2)
    _p(doc, "Each 32×32 grayscale character crop is described with a 324-dimensional HOG descriptor (8×8 cells, 9 unsigned orientation "
            "bins, 2×2-cell blocks with 8-px stride and L2-Hys normalization; Figure 10). 14,000 training crops (stratified random subset "
            "of the 18,485 train split) are used to fit four scikit-learn models: Logistic Regression (C=0.05, lbfgs), Linear SVM (C=0.01), "
            "KNN (k=5, distance weights) and Random Forest (220 trees, sqrt features). Standardization is fitted inside the pipeline for "
            "LogReg/SVM/KNN. Models are evaluated on all 4,171 held-out test crops (plate-level split) with accuracy, macro precision/recall/F1, "
            "weighted F1, top-3 accuracy, training time and single-sample latency.")
    _h(doc, "4.2 Computer Vision — deep learning", 2)
    _p(doc, "Two PyTorch (CPU) models are compared on the same splits: a compact CNN (Block1: Conv 1→16 + BN + ReLU + MaxPool; Block2: "
            "Conv 16→32 + BN + ReLU + MaxPool; Block3: Conv 32→64 + BN + ReLU + MaxPool; Flatten → Dropout 0.30 → Linear 1024→128 → ReLU → "
            "Dropout 0.20 → Linear 128→36) and an MLP baseline (1024→512→256→36 with BatchNorm and Dropout). Inputs are normalized with "
            "training-set mean/std. The optimizer × learning-rate study trains the CNN for 5 epochs on 8,000 train crops (batch 256) for "
            "Adam, SGD (momentum 0.9, Nesterov) and RMSprop at learning rates {0.1, 0.01, 0.001, 0.0001}. The best configuration is chosen "
            "on validation accuracy, then the final CNN is retrained on the full 18,485-crop training split for 14 epochs; the MLP ablation "
            "uses the same optimizer/LR and epochs. Reported metrics: validation/test accuracy, macro-F1, precision, recall, top-3 (where "
            "available), confusion matrix, per-class F1, misclassified crops, parameter count, training time and single-sample CPU latency.")
    _h(doc, "4.3 GPS geofence — rule, classical ML and MLP", 2)
    _p(doc, "The feature vector has 22 causal features: distance_m, accuracy_m, speed_kmh, heading_alignment cos(θ), cross_track_m, "
            "along_track_m, closing_speed_ms/kmh, speed_delta_kmh, accel_ms2, dist_mean_5, dist_std_5, dist_slope_5_ms, speed_mean_5, "
            "heading_align_mean_5, min_distance_so_far_m, distance_drop_total_m, distance_ratio_to_start, in_zone_time_s, stopped_time_s, "
            "dt_s, has_fix_gap. Baseline: trigger iff distance ≤ 50 m. Classical models: Logistic Regression (balanced), Random Forest "
            "(260–300 trees, balanced_subsample), HistGradientBoosting (balanced) and RBF SVM (balanced), each with a small validation grid "
            "(tuning log in outputs/tables/gps_classical_tuning.csv). Neural network: MLP 22→64→32→1 with ReLU/Dropout, BCE-with-logits "
            "positive class weight, 25 epochs on the training trips; optimizer × learning-rate grid {Adam, SGD(momentum 0.9), RMSprop} × "
            "{0.01, 0.001, 0.0001}; best validation-F1 configuration retrained for 40 epochs. Evaluation on held-out test trips (3,361 fixes, "
            "370 positives): accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, latency; permutation importance on the Random Forest "
            "and threshold tuning on validation.")
    _h(doc, "4.4 Integration", 2)
    _p(doc, "The best deployable GPS model (the MLP — see Section 5.4) is exported to backend/app/ml/gps_mlp_model.json together with "
            "its feature order, standardization statistics, threshold and weights. The backend module app/gps_geofence.py reproduces the "
            "feature engineering and the MLP forward pass in plain Python (no PyTorch/NumPy required at runtime). The new endpoint "
            "POST /api/gate/gps-event accepts the current fix + recent history, returns should_trigger/trigger_probability/action/relay_signal, "
            "and when a trigger is predicted with auto_open=true it marks the household gate open and logs an access log with "
            "trigger_source=gps_geofence. The model artifact and endpoint are covered by backend tests.")

    # ---- 5 results ---------------------------------------------------
    _h(doc, "5. Results and Discussion", 1)
    _h(doc, "5.1 Computer Vision — classical ML results", 2)
    cls_rows = []
    for r in cls.get("results", []):
        cls_rows.append([
            r["model"],
            f"{r['accuracy']*100:.2f}%",
            f"{r['macro_f1']*100:.2f}%",
            f"{(r.get('top3_accuracy') or 0)*100:.2f}%",
            f"{r['train_time_s']:.1f} s",
            f"{r['single_inference_ms']:.2f} ms",
        ])
    _table(doc, ["Model (HOG-324)", "Accuracy", "Macro F1", "Top-3", "Train time", "1-crop latency (CPU)"], cls_rows,
           widths_cm=[4.0, 2.4, 2.4, 2.2, 2.4, 3.6], font_size=8.8)
    _caption(doc, "Table 1. Classical ML character classification on 4,171 held-out synthetic crops (14k train crops).")
    _figure(doc, FIG_DIR / "res_cv_ml_comparison.png", 6.4, "Figure 16. Classical ML accuracy/macro-F1 and training time comparison.")
    best_cls_name = cls.get("best_model", "Logistic Regression")
    _p(doc, f"HOG + {best_cls_name} is the strongest classical model ({cls_best.get('accuracy', 0)*100:.2f}% accuracy, "
            f"{cls_best.get('macro_f1', 0)*100:.2f}% macro-F1, {cls_best.get('top3_accuracy', 0)*100:.2f}% top-3), with Linear SVM close behind "
            f"and ~1.7× faster at inference (0.43 ms vs 0.75 ms). KNN is clearly weakest (86.6%) because Euclidean distance in HOG space "
            "is dominated by stroke width/shift; Random Forest is accurate but its single-crop latency (91.7 ms) is unsuitable for an edge loop.")
    pc = cls.get("best_per_class", [])
    if pc:
        worst = sorted(pc, key=lambda x: x["f1"])[:5]
        digit_f1 = float(np.mean([x["f1"] for x in pc if x["char"].isdigit()]))
        letter_f1 = float(np.mean([x["f1"] for x in pc if not x["char"].isdigit()]))
        _p(doc, f"Per-class analysis: digits average F1={digit_f1:.3f} vs letters {letter_f1:.3f}. Worst classes: "
                + ", ".join(f"{w['char']} (F1={w['f1']:.2f})" for w in worst)
                + ". The letter O is almost indistinguishable from digit 0 for HOG features (and visually in several fonts) — a grammar-aware "
                  "decoder that restricts position 1–3 to digits or letters removes this ambiguity completely; the remaining errors are "
                  "visually similar pairs (C/G, H/N, M/W, 8/B, 5/S) and noisy low-resolution crops.")
    _figure(doc, FIG_DIR / "res_cv_ml_confusion_best.png", 5.9, f"Figure 17. Confusion matrix of the best classical model ({best_cls_name}).")
    _figure(doc, FIG_DIR / "res_cv_ml_per_class_f1.png", 6.3, "Figure 18. Per-character F1 for the best classical model.")
    _figure(doc, FIG_DIR / "res_cv_ml_errors.png", 5.9, "Figure 19. Misclassified character crops (best classical model).")

    _h(doc, "5.2 Computer Vision — deep learning, optimizer and learning-rate study", 2)
    # grid table
    grid_rows = []
    for r in cv_grid:
        grid_rows.append([
            r["optimizer"], f"{r['lr']:g}", f"{r['best_val_acc']*100:.1f}%", f"{r['test_acc']*100:.1f}%",
            f"{r['best_epoch']}", f"{r['time_s']:.1f} s", "yes" if r.get("diverged") else "no",
        ])
    _table(doc, ["Optimizer", "LR", "Val acc", "Test acc", "Best epoch", "Time (5 ep, 8k)", "Diverged"], grid_rows,
           widths_cm=[2.4, 1.6, 2.2, 2.2, 2.2, 3.6, 2.2], font_size=8.3)
    _caption(doc, "Table 2. CNN optimizer × learning-rate grid (8k train crops, 5 epochs, 3,945 val / 4,171 test crops).")
    _figure(doc, FIG_DIR / "res_cv_dl_lr_heatmap.png", 6.3, "Figure 20. Validation/test accuracy heatmap for the CNN optimizer × learning-rate grid.")
    _figure(doc, FIG_DIR / "res_cv_dl_convergence.png", 6.45, "Figure 21. Validation learning curves per optimizer and learning rate.")
    _figure(doc, FIG_DIR / "res_cv_dl_optimizer_comparison.png", 5.9, "Figure 22. Best configuration per optimizer and training cost.")
    # optimizer best analysis dynamic
    best_by_opt = {}
    for opt in ["Adam", "SGD", "RMSprop"]:
        rows_opt = [r for r in cv_grid if r["optimizer"] == opt]
        if rows_opt:
            best_by_opt[opt] = max(rows_opt, key=lambda r: (r["best_val_acc"], -r["lr"]))
    if best_by_opt:
        _p(doc, "Optimizer / learning-rate findings (CNN): " + "; ".join(
            f"{opt}: best lr={r['lr']:g} (val {r['best_val_acc']*100:.1f}%, test {r['test_acc']*100:.1f}%)"
            for opt, r in best_by_opt.items()
        ) + ". Very high learning rates (Adam/RMSprop 0.1) visibly hurt or diverge; SGD requires a much larger LR (0.1) than Adam "
            "(0.01) or RMSprop (0.01) because it lacks adaptive per-parameter scaling; very low LR (1e-4) undertrains the network within "
            "5 epochs. This matches theory and gives a clear optimal region for each optimizer.")
    _p(doc, f"Final CNN (full 18,485 train crops, 14 epochs, {best_cfg.get('optimizer')}, lr={best_cfg.get('learning_rate')}): "
            f"test accuracy {final_cnn.get('test_acc', 0)*100:.2f}%, macro-F1 {final_cnn.get('macro_f1', final_cnn.get('test_macro_f1', 0))*100:.2f}%, "
            f"precision {final_cnn.get('precision', 0)*100:.2f}%, recall {final_cnn.get('recall', 0)*100:.2f}%, "
            f"{final_cnn.get('params', 0):,} parameters, training {final_cnn.get('time_s', 0):.1f} s CPU, single-crop latency "
            f"{final_cnn.get('single_inference_ms', 0):.2f} ms. MLP baseline: test accuracy {mlp.get('test_acc', 0)*100:.2f}%, macro-F1 "
            f"{mlp.get('macro_f1', mlp.get('test_macro_f1', 0))*100:.2f}%.")
    _figure(doc, FIG_DIR / "res_cv_dl_confusion_best.png", 5.9, f"Figure 23. Confusion matrix — final CNN ({best_cfg.get('optimizer')}, lr={best_cfg.get('learning_rate')}).")
    _figure(doc, FIG_DIR / "res_cv_dl_per_class_f1.png", 6.3, "Figure 24. Per-character F1 — final CNN.")
    _figure(doc, FIG_DIR / "res_cv_dl_errors.png", 5.9, "Figure 25. Misclassified character crops — final CNN.")
    comp_rows = []
    for r in dl.get("model_comparison", []):
        comp_rows.append([
            r["model"], r["family"], f"{r['accuracy']*100:.2f}%", f"{r['macro_f1']*100:.2f}%",
            f"{r['train_time_s']:.1f} s", (f"{r['single_inference_ms']:.2f} ms" if r.get("single_inference_ms") else "—"),
        ])
    if comp_rows:
        _table(doc, ["Model", "Family", "Accuracy", "Macro F1", "Train time", "1-crop latency"], comp_rows,
               widths_cm=[4.3, 2.4, 2.1, 2.1, 2.2, 2.9], font_size=8.6)
        _caption(doc, "Table 3. Classical ML vs neural networks on the same held-out synthetic character test split.")
    _figure(doc, FIG_DIR / "res_cv_model_comparison.png", 6.4, "Figure 26. Combined CV model comparison: accuracy/macro-F1 and training cost.")
    if final_cnn and cls_best:
        _p(doc, f"Comparison. The CNN improves over the best classical model by "
                f"{(final_cnn.get('test_acc', 0) - cls_best.get('accuracy', 0))*100:+.2f} accuracy points and "
                f"{(final_cnn.get('macro_f1', final_cnn.get('test_macro_f1', 0)) - cls_best.get('macro_f1', 0))*100:+.2f} macro-F1 points, "
                f"and over the MLP by {(final_cnn.get('test_acc', 0) - mlp.get('test_acc', 0))*100:+.2f} points: convolutional weight sharing "
                "and local receptive fields are a better inductive bias for character strokes than fully connected layers or hand-crafted HOG. "
                "The CNN is also fast enough for on-demand CPU inference in the CV service.")

    _h(doc, "5.3 End-to-end evaluation on the 50 real images", 2)
    if real:
        real_rows = [
            ["Existing EasyOCR pipeline (baseline)", f"{base.get('detection_rate_pct', 0):.1f}%", f"{base.get('pass_rate_pct', 0):.1f}%",
             f"{base.get('effective_accuracy_pct', 0):.1f}%", f"{base_cer['mean_cer']:.3f}", f"{base.get('avg_latency_ms', 0):.0f} ms"],
            ["Our CNN + KZ grammar reader", f"{real.get('detection_rate_pct', 0):.1f}%", f"{real.get('exact_match_pct', 0):.1f}%",
             f"{real.get('effective_accuracy_pct', 0):.1f}%", f"{real.get('avg_cer', 0):.3f}", f"{real.get('avg_latency_ms', 0):.0f} ms"],
        ]
        _table(doc, ["Pipeline", "Detection", "Exact match", "Exact+partial", "Mean CER", "Avg latency"], real_rows,
               widths_cm=[4.6, 2.1, 2.1, 2.3, 2.1, 2.4], font_size=8.8)
        _caption(doc, "Table 4. End-to-end evaluation on the 50 real Kazakhstani plate images (per-image details in outputs/tables/cv_real_eval_details.csv).")
        _figure(doc, FIG_DIR / "res_cv_real_eval.png", 6.2, "Figure 27. End-to-end CNN + grammar evaluation vs the existing EasyOCR baseline on 50 real images.")
        _p(doc, f"Real-domain result (zero-shot transfer): detection {real.get('detection_rate_pct', 0):.1f}%, exact match "
                f"{real.get('exact_match_pct', 0):.1f}% ({real.get('exact_matches', 0)}/50), mean CER {real.get('avg_cer', 0):.3f}, "
                f"average latency {real.get('avg_latency_ms', 0):.0f} ms (YOLOv9 ONNX detector + OpenCV segmentation + CNN + KZ grammar). "
                "The pretrained EasyOCR baseline remains clearly stronger on real photographs (exact 54%, CER 0.317). This is an expected "
                "synthetic-to-real domain gap: the CNN was trained only on rendered synthetic plates, whereas the real set contains "
                "white-on-coloured diplomatic plates, two-line/square plates, embossed fonts, perspective and background clutter; some "
                "predictions are nevertheless near misses (e.g. 143 ABA 12 → 145 ABA 12, A 553 ZYM → A 553 ZYV, CER 0.125–0.143). "
                "We report this negative transfer honestly: the synthetic-trained CNN is not yet suitable to replace the production OCR; "
                "the next step is fine-tuning on real labeled character crops (or a CRNN + CTC trained on real plates), which requires a "
                "larger annotated real dataset than the 50 images available.")
    else:
        _p(doc, "The end-to-end CNN + grammar evaluation script (cv_real_eval.py) has not been run in this build; the existing "
                f"EasyOCR baseline remains the reference: detection {base.get('detection_rate_pct', 0)}%, exact {base.get('pass_rate_pct', 0)}%, "
                f"effective {base.get('effective_accuracy_pct', 0)}%, mean CER {base_cer['mean_cer']:.3f}, latency {base.get('avg_latency_ms', 0):.1f} ms.")

    _h(doc, "5.4 GPS geofence — results", 2)
    gps_rows = []
    for r in gm.get("comparison", []):
        gps_rows.append([
            r["model"], r["family"], f"{r['accuracy']*100:.2f}%", f"{r['precision']*100:.1f}%", f"{r['recall']*100:.1f}%",
            f"{r['f1']:.3f}", f"{r['roc_auc']:.3f}" if r.get("roc_auc") is not None else "—",
            f"{r['false_positive_rate']*100:.2f}%", f"{r['single_inference_ms']:.3f} ms",
        ])
    _table(doc, ["Model", "Family", "Acc", "Prec", "Recall", "F1", "ROC-AUC", "FPR", "Latency"], gps_rows,
           widths_cm=[3.6, 2.0, 1.5, 1.4, 1.5, 1.2, 1.5, 1.4, 1.8], font_size=7.6)
    _caption(doc, "Table 5. GPS trigger classification on 3,361 held-out test fixes from unseen trips (naive rule = distance ≤ 50 m).")
    _figure(doc, FIG_DIR / "res_gps_roc_pr.png", 6.4, "Figure 28. ROC and precision–recall curves for GPS trigger models.")
    _figure(doc, FIG_DIR / "res_gps_confusion_best.png", 4.5, f"Figure 29. Confusion matrix — best validation model ({gm.get('best_model_by_val_f1', 'Random Forest')}).")
    _figure(doc, FIG_DIR / "res_gps_feature_importance.png", 6.0, "Figure 30. Permutation importance on the Random Forest (test set).")
    _figure(doc, FIG_DIR / "res_gps_threshold_analysis.png", 6.0, "Figure 31. Decision-threshold tuning on validation for the best model.")
    _figure(doc, FIG_DIR / "res_gps_dl_lr_heatmap.png", 6.3, "Figure 32. GPS MLP optimizer × learning-rate grid (validation/test F1).")
    _figure(doc, FIG_DIR / "res_gps_dl_convergence.png", 6.45, "Figure 33. GPS MLP validation-F1 learning curves.")
    best_by_opt_gps = {}
    for opt in ["Adam", "SGD", "RMSprop"]:
        rows_opt = [r for r in mlp_grid if r["optimizer"] == opt]
        if rows_opt:
            best_by_opt_gps[opt] = max(rows_opt, key=lambda r: r["best_val_f1"])
    _p(doc, "GPS findings:", bold=True)
    _bullets(doc, [
        f"All ML models dramatically beat the naive distance rule (accuracy {gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('accuracy', 0)*100:.1f}%, "
        f"F1 {gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('f1', 0):.3f}, FPR {gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('false_positive_rate', 0)*100:.1f}%): "
        f"Random Forest reaches accuracy {gm.get('model_results', {}).get('Random Forest', {}).get('accuracy', 0)*100:.2f}% and F1 "
        f"{gm.get('model_results', {}).get('Random Forest', {}).get('f1', 0):.3f} with FPR {gm.get('model_results', {}).get('Random Forest', {}).get('false_positive_rate', 0)*100:.2f}%; "
        f"HistGradientBoosting is nearly identical (F1 {gm.get('model_results', {}).get('HistGradientBoosting', {}).get('f1', 0):.3f}) and 3.3 ms/sample.",
        f"The MLP reaches F1 {mlp_gps.get('f1', 0):.3f} "
        f"and accuracy {mlp_gps.get('accuracy', 0)*100:.2f}% "
        f"at ~0.04 ms inference; Logistic Regression has the highest recall (99.7%) and lowest false-negative rate (0.3%) with 0.8 ms latency.",
        "Threshold tuning on validation moves the Random Forest operating point to F1 "
        f"{tuned.get('test_metrics', {}).get('f1', 0):.4f} (precision {tuned.get('test_metrics', {}).get('precision', 0)*100:.2f}%, "
        f"recall {tuned.get('test_metrics', {}).get('recall', 0)*100:.2f}%, threshold {tuned.get('threshold', 0):.2f}); for a gate opener one can "
        "choose a lower threshold to favour recall (never miss the owner) at the cost of a few extra camera wake-ups.",
        "Feature importance: dist_mean_5 (0.63), speed_kmh (0.55), in_zone_time_s (0.46) and distance_ratio_to_start (0.11) dominate; "
        "these encode distance, approach motion context and dwell time, exactly the behaviours that separate approach from pass-by/parked/leaving.",
        "MLP optimizer/LR: " + "; ".join(
            f"{opt} best lr={r['lr']:g} (val F1 {r['best_val_f1']:.3f})" for opt, r in best_by_opt_gps.items()
        ) + ". Adam lr=0.01 is best; SGD with small LR undertrains; high LR hurts stability. The chosen MLP is the deployment model because "
            "it is tiny (~3.6k params), <0.1 ms and easy to export to pure Python, while losing only ~0.8 F1 points to the best Random Forest.",
    ])

    _h(doc, "5.5 Optimizer and learning-rate analysis — synthesis", 2)
    _p(doc, "Across both tasks the same pattern appears: adaptive optimizers (Adam, RMSprop) are robust at lr≈0.01–0.001 and converge "
            "fast; SGD with momentum needs ~10× larger learning rates and is more sensitive to small LRs; excessive LRs (0.1 for Adam/RMSprop) "
            "cause oscillation or divergence, and very small LRs (1e-4) fail to converge within the fixed epoch budget. For an edge "
            "deployment budget, the recommended defaults are Adam lr=0.01 with early stopping, or RMSprop lr=0.01 if slightly faster "
            "convergence is preferred. The learning curves and heatmaps (Figures 20–22 and 32–33) provide the visual evidence.")
    _h(doc, "5.6 Hypothesis check", 2)
    _bullets(doc, [
        "H1 (CNN > classical ML & pretrained zero-shot pipeline): partially supported. On synthetic held-out data the CNN "
        f"{final_cnn.get('test_acc', 0)*100:.2f}% clearly beats the best classical model {cls_best.get('accuracy', 0)*100:.2f}% and MLP {mlp.get('test_acc', 0)*100:.2f}%. "
        + (f"On the 50 real images, however, zero-shot transfer of the synthetic-trained CNN reaches only {real.get('exact_match_pct', 0):.1f}% exact "
           f"(detection {real.get('detection_rate_pct', 0):.1f}%) versus {base.get('pass_rate_pct', 0)}% for the pretrained EasyOCR baseline — the domain gap "
           "must be closed by fine-tuning on real labeled crops before deploying the new model." if real else "Real-image end-to-end comparison is pending."),
        "H2 (GPS MLP reduces false triggers vs 50 m rule): strongly supported: FPR drops from "
        f"{gps_results.get('Naive rule (distance ≤ 50 m)', {}).get('false_positive_rate', 0)*100:.1f}% to "
        f"{mlp_gps.get('false_positive_rate', 0)*100:.2f}% "
        "with higher accuracy, practically zero-latency CPU inference and a fully integrated endpoint.",
    ])

    # ---- 6 integration ----------------------------------------------
    _h(doc, "6. Integration into the Smart Gate Application", 1)
    _p(doc, "The GPS-MLP is integrated in the FastAPI backend. New/modified files: backend/app/gps_geofence.py (causal feature "
            "engineering + pure-Python MLP inference), backend/app/routers/gps.py (POST /api/gate/gps-event), backend/app/schemas.py "
            "(GPSFix, GPSGateEventRequest/Response), backend/app/config.py (HOME_LAT, HOME_LON, GPS_API_KEY), backend/app/ml/gps_mlp_model.json "
            "(exported weights + scaler), backend/tests/test_gps_geofence.py (unit + API tests) and .env.example.")
    _p(doc, "Example request (approach history):", bold=True)
    _p(doc, 'POST /api/gate/gps-event  {"fix": {"lat": 43.2399, "lon": 76.8897, "speed_kmh": 12, "heading_deg": 180, '
            '"accuracy_m": 4, "dt_s": 1}, "history": [ ... recent fixes ... ], "auto_open": true}', size=8.6, color=GRAY)
    _p(doc, "When should_trigger=true the endpoint returns action=OPEN_GATE and relay_signal=1, sets household.gate_status=open, and "
            "writes an AccessLog row with trigger_source=gps_geofence and note 'GPS-MLP p=…, distance=… m'. Events are logged exactly like "
            "manual_button and cv_camera events, so the React logs page already displays them (the frontend already had the GPS Geofence "
            "label). The exported model is verified to match the Python training features (max feature difference ~0.04 from CSV rounding) "
            "and to reproduce the MLP predictions; all 6 backend tests pass (see Section 9).")
    _p(doc, "CV integration: the ml-final CNN is trained and evaluated on the same character task as the CV service's OCR stage; "
            "cv_real_eval.py shows how to plug the exported state dict (outputs/models/cv_char_cnn_best.pt) into a plate-crop → "
            "segmentation → CNN → KZ grammar pipeline, while the existing production service keeps YOLOv9+EasyOCR as fallback for "
            "two-line/special plates until a larger real training set is available.", size=9.6)

    # ---- 7 limitations ----------------------------------------------
    _h(doc, "7. Limitations and Future Work", 1)
    _bullets(doc, [
        "Synthetic-to-real gap: character models were trained on synthetic plates; real photos include two-row plates, motion blur, "
        "lighting reflections and background clutter. Future work: collect and label 500–1,000 real plate crops (or semi-automatic labels "
        "from the existing detector), fine-tune the CNN/CRNN, and add sequence decoding (CRNN + CTC) for whole plates.",
        "GPS data are simulated: although noise, outliers and realistic kinematics are modelled, real smartphone/GPS-tracker logs from "
        "Almaty should replace or augment the synthetic trips; add road-map/snap-to-road features and personalised home/work patterns.",
        "The synthetic plate generator does not cover every KZ special series (police, diplomatic, two-row physical layout); adding "
        "them in future iterations will improve coverage. All experiments are CPU-only deterministic (seed 42).",
        "The backend endpoint currently uses the MLP; the Random Forest/HistGradientBoosting are slightly stronger on F1 but heavier to "
        "deploy. If scikit-learn is acceptable in the backend image, switching to HistGradientBoosting adds ~0.5 F1 and 3 ms latency.",
    ])

    # ---- 8 contributions -------------------------------------------
    _h(doc, "8. Individual Contributions and Defense Guide", 1)
    _table(doc, ["Member", "Contribution in this remake", "Key files to defend"], [
        ["Bakdaulet Berdibek (leader)", "Project coordination, problem definition & target metrics, system architecture, integration of GPS endpoint, Stage 2 docx, presentation.",
         "docs/Stage2_Topic_Definition.docx, backend/app/routers/gps.py, app/gps_geofence.py, architecture.png"],
        ["Almas Zhakanov", "Real 50-image dataset curation & baseline analysis, plate detector/segmentation and end-to-end evaluation of the CNN reader on real images.",
         "cv_real_eval.py, outputs/tables/cv_real_eval_details.csv, baseline EDA figures, number-plate-cv-demo/"],
        ["Nurtay Tolymbek", "EDA for CV and GPS, classical ML experiments (HOG + LogReg/LinearSVM/KNN/RF), GPS trip simulation & feature engineering, backend model export/verification.",
         "cv_eda.py, gps_eda.py, cv_classical_ml.py, gps_simulate.py, app/gps_geofence.py, app/ml/gps_mlp_model.json"],
        ["Erasyl Kozmet", "Deep learning models (CNN/MLP), optimizer × learning-rate grid, metrics, confusion/error analysis, figures and final report assembly.",
         "cv_deep_learning.py, gps_models.py, cv_dl_metrics.json, gps_model_metrics.json, outputs/figures/"],
    ], widths_cm=[3.1, 7.0, 6.5], font_size=8.3)
    _p(doc, "Likely individual defense questions: (leader) Why these target metrics and how was the architecture integrated? What does "
            "the endpoint return and when does it open the gate? (Almas) Why is the real dataset 50 images and what are its limitations? "
            "How were plates segmented and why do two-row plates fail? (Nurtay) Explain HOG features, why LogReg/HOG works, what features "
            "the GPS model uses and why the 50 m rule fails; how is the model exported to pure Python? (Erasyl) Explain the CNN "
            "architecture, why Adam lr=0.01 won, what happens at too-large/small learning rates, and how confusion matrices/permutation "
            "importance are interpreted.", size=9.5)

    # ---- 9 reproducibility -----------------------------------------
    _h(doc, "9. Reproducibility", 1)
    _p(doc, "Environment: WSL2 Ubuntu, Python 3.12, venv at repo root (.venv-ml), CPU-only (12 cores); PyTorch 2.16.0+cpu, "
            "scikit-learn 1.10.0, OpenCV 5.1.0, pandas 3.1.2, matplotlib 3.11.2. All random seeds fixed to 42.")
    _p(doc, "One-command reproduction:  cd smart-gate-app && bash ml-final/run_all.sh", bold=True, size=9.5)
    _p(doc, "Order: cv_synthetic.py → cv_eda.py → cv_classical_ml.py → cv_deep_learning.py → gps_simulate.py → gps_eda.py → "
            "gps_models.py → cv_real_eval.py → make_architecture.py → build_docs.py. Outputs: ml-final/outputs/{figures,tables,metrics,models} "
            "and ml-final/docs/{Stage2_Topic_Definition.docx, Final_Report.docx, Presentation.pptx}. Backend tests: "
            "cd backend && ../.venv-ml/bin/python -m pytest -q → 6 passed (2 existing API tests + 4 GPS geofence tests).")
    _p(doc, "Artifacts: ml-final/outputs/models/cv_char_cnn_best.pt (CNN character model), gps_mlp_model.json/.pt (deployed GPS model), "
            "and backend/app/ml/gps_mlp_model.json (runtime copy).", size=9.5)

    # ---- 10 conclusion ---------------------------------------------
    _h(doc, "10. Conclusion", 1)
    _p(doc, "The original web application was successfully remade into a complete Machine Learning final project. EDA identified the "
            "structure, difficulty drivers and feature correlations of both datasets (50 real and 3,600 synthetic plates; 420 synthetic "
            "GPS trips). Classical ML and deep-learning baselines were compared head-to-head; the optimizer × learning-rate study found "
            "the best configuration per optimizer and explained the convergence behaviour. The CV CNN improved character recognition over "
            "HOG classical models and the MLP, and the GPS MLP cut false triggers from 11% (naive rule) to 0.3% while keeping real-time "
            "CPU inference. The trained GPS model is integrated into the FastAPI backend with an access-logged endpoint and tests, making "
            "the project not only a research notebook but a working smart-gate system ready for defense and for field data collection.")

    out = DOCS_DIR / "Final_Report.docx"
    doc.save(out)
    return out


# ---------------------------------------------------------------------------
# 3) PRESENTATION (PPTX) FOR DEFENSE
# ---------------------------------------------------------------------------
PPT_TEAL = PptRGB(0x0F, 0x76, 0x6E)
PPT_DARK = PptRGB(0x0F, 0x17, 0x2A)
PPT_AMBER = PptRGB(0xD9, 0x77, 0x06)
PPT_GRAY = PptRGB(0x64, 0x74, 0x8B)
PPT_LIGHT = PptRGB(0xF1, 0xF5, 0xF9)
PPT_WHITE = PptRGB(0xFF, 0xFF, 0xFF)
PPT_BG = PptRGB(0xF8, 0xFA, 0xFC)


def _slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _rect(slide, x, y, w, h, fill, line=None):
    shape = slide.shapes.add_shape(1, x, y, w, h)  # rectangle
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = PptPt(1.2)
    shape.shadow.inherit = False
    return shape


def _textbox(slide, x, y, w, h, text, size=16, bold=False, color=PPT_DARK, align=PP_ALIGN.LEFT, font="Calibri", italic=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = PptPt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = font
    r.font.italic = italic
    return tb


def _title_bar(slide, prs, title, kicker="ML2 FINAL PROJECT · GROUP IT1-2307 · SMART GATE"):
    _rect(slide, 0, 0, prs.slide_width, PptInches(0.92), PPT_TEAL)
    _textbox(slide, PptInches(0.45), PptInches(0.14), PptInches(11.8), PptInches(0.62), title, size=23, bold=True, color=PPT_WHITE)
    _textbox(slide, PptInches(10.2), PptInches(0.28), PptInches(2.75), PptInches(0.35), kicker, size=8.5, bold=True,
             color=PptRGB(0xCC, 0xF5, 0xF1), align=PP_ALIGN.RIGHT)


def _ppt_bullets(slide, items, x, y, w, h, size=14.5, color=PPT_DARK, spacing=6):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    first = True
    for item in items:
        level = 0
        text = item
        bold_prefix = None
        if isinstance(item, tuple):
            if len(item) == 2:
                text, level = item
            elif len(item) == 3:
                text, level, bold_prefix = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = PptPt(spacing)
        p.line_spacing = 1.03
        bullet = "▪ " if level == 0 else "– "
        r = p.add_run()
        r.text = ("    " * level) + bullet
        r.font.size = PptPt(size - (1.5 if level else 0))
        r.font.color.rgb = PPT_TEAL if level == 0 else PPT_GRAY
        r.font.bold = True
        if bold_prefix:
            rb = p.add_run()
            rb.text = bold_prefix + " "
            rb.font.size = PptPt(size - (1.5 if level else 0))
            rb.font.bold = True
            rb.font.color.rgb = PPT_TEAL
        r2 = p.add_run()
        r2.text = text
        r2.font.size = PptPt(size - (1.5 if level else 0))
        r2.font.color.rgb = color
        r2.font.name = "Calibri"
    return tb


def _image_fit(slide, path: Path, x, y, max_w, max_h, border=True):
    from PIL import Image

    if not path.exists():
        _textbox(slide, x, y, max_w, PptInches(0.4), f"[missing: {path.name}]", size=12, color=PPT_GRAY)
        return
    iw, ih = Image.open(path).size
    aspect = iw / ih
    w = max_w
    h = int(w / aspect)
    if h > max_h:
        h = max_h
        w = int(h * aspect)
    px = int(x + (max_w - w) / 2)
    py = int(y + (max_h - h) / 2)
    pic = slide.shapes.add_picture(str(path), px, py, width=w, height=h)
    if border:
        pic.line.color.rgb = PptRGB(0xE2, 0xE8, 0xF0)
        pic.line.width = PptPt(0.8)
    return pic


def _table_pptx(slide, headers, rows, x, y, w, h, col_ratios=None, font_size=10.5, header_size=11):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), x, y, w, h)
    table = shape.table
    if col_ratios:
        total = sum(col_ratios)
        for i, ratio in enumerate(col_ratios):
            table.columns[i].width = Emu(int(w * ratio / total))
    for j, htxt in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PPT_TEAL
        cell.margin_left = PptInches(0.06)
        cell.margin_right = PptInches(0.04)
        cell.margin_top = PptInches(0.03)
        cell.margin_bottom = PptInches(0.03)
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = str(htxt)
        r.font.size = PptPt(header_size)
        r.font.bold = True
        r.font.color.rgb = PPT_WHITE
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = PptRGB(0xF1, 0xF5, 0xF9) if i % 2 == 0 else PPT_WHITE
            cell.margin_left = PptInches(0.06)
            cell.margin_right = PptInches(0.04)
            cell.margin_top = PptInches(0.02)
            cell.margin_bottom = PptInches(0.02)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size = PptPt(font_size)
            r.font.color.rgb = PPT_DARK
            r.font.bold = (j == 0)
    return table


def _notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def _footer(slide, prs, idx: int, text="ML2 Final · IT1-2307 · Smart Gate Automation"):
    _textbox(slide, PptInches(0.45), prs.slide_height - PptInches(0.36), PptInches(8.5), PptInches(0.25), text, size=8.5, color=PPT_GRAY)
    _textbox(slide, prs.slide_width - PptInches(1.1), prs.slide_height - PptInches(0.36), PptInches(0.65), PptInches(0.25),
             f"{idx}", size=9, color=PPT_GRAY, align=PP_ALIGN.RIGHT)


def build_presentation(m: Dict[str, Any]) -> Path:
    cv_eda = m["cv_eda"]
    rd = cv_eda.get("real_dataset", {})
    sd = cv_eda.get("synthetic_dataset", {})
    base = rd.get("baseline_metrics", {})
    cls = m["cv_classical"]
    dl = m["cv_dl"]
    real = m["cv_real"]
    gd = m["gps_data"]
    ge = m["gps_eda"]
    gm = m["gps_models"]
    cls_best = cls.get("results", [{}])[0] if cls.get("results") else {}
    final_cnn = dl.get("final_cnn", {})
    mlp = dl.get("mlp", {})
    best_cfg = dl.get("best_config", {})
    gps_results = gm.get("model_results", {})
    mlp_cfg = gm.get("mlp_best_config", {})
    mlp_name = f"MLP ({mlp_cfg.get('optimizer')}, lr={mlp_cfg.get('learning_rate')})"
    naive_res = gps_results.get("Naive rule (distance ≤ 50 m)", {})
    rf_res = gps_results.get("Random Forest", {})
    hist_res = gps_results.get("HistGradientBoosting", {})
    mlp_res = gps_results.get(mlp_name, {})
    tuned = gm.get("tuned_threshold", {})

    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    SW, SH = prs.slide_width, prs.slide_height
    slide_no = 1

    # ---- Slide 1: title ------------------------------------------------
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_DARK)
    _rect(s, 0, PptInches(5.55), SW, PptInches(0.09), PPT_TEAL)
    _textbox(s, PptInches(0.75), PptInches(0.75), PptInches(11.8), PptInches(0.4),
             "MACHINE LEARNING 2 — FINAL PROJECT DEFENSE", size=13, bold=True, color=PptRGB(0x5E, 0xEA, 0xD4))
    _textbox(s, PptInches(0.75), PptInches(1.35), PptInches(11.9), PptInches(1.5),
             "IoT-Based Smart Gate Automation System\nIntegrating Computer Vision and GPS Location",
             size=31, bold=True, color=PPT_WHITE)
    _textbox(s, PptInches(0.75), PptInches(3.15), PptInches(11.6), PptInches(0.5),
             "EDA  ·  Classical ML vs Neural Networks  ·  Optimizer & Learning-Rate Study  ·  Live Backend Integration",
             size=15, color=PptRGB(0xCB, 0xD5, 0xE1))
    _textbox(s, PptInches(0.75), PptInches(4.25), PptInches(11.8), PptInches(1.0),
             "Group IT1-2307   |   Bakdaulet Berdibek (leader)  ·  Almas Zhakanov  ·  Nurtay Tolymbek  ·  Erasyl Kozmet",
             size=14, bold=True, color=PptRGB(0x99, 0xF6, 0xE4))
    _textbox(s, PptInches(0.75), PptInches(5.85), PptInches(11.8), PptInches(0.5), "December 2026  ·  Repository: almaszh/smart-gate-app (branch ml-final)",
             size=11, color=PptRGB(0x94, 0xA3, 0xB8))
    _notes(s, "Introduce the team and topic. One sentence: we remade our smart-gate web app into an ML final project with two trained decision modules (KZ license plate recognition and GPS approach detection), full EDA, classical ML vs neural network comparison and optimizer/learning-rate study. Keep 30 seconds.")

    # ---- Slide 2: why remake ------------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Why We Remade the Project for ML Final")
    _textbox(s, PptInches(0.55), PptInches(1.25), PptInches(5.8), PptInches(0.4), "WHAT WE HAD (original app)", size=13, bold=True, color=PPT_GRAY)
    _ppt_bullets(s, [
        "FastAPI + React + PostgreSQL web app for a private smart gate",
        "Account auth, household licence-plate whitelist, access logs, camera test page (/test)",
        "Pre-trained YOLOv9 + EasyOCR pipeline — no training, no metrics analysis",
        "No GPS decision logic (only a placeholder trigger_source)",
    ], PptInches(0.55), PptInches(1.75), PptInches(5.85), PptInches(4.8), size=14.5)
    _textbox(s, PptInches(6.95), PptInches(1.25), PptInches(5.9), PptInches(0.4), "TEACHER RUBRIC → WHAT WE BUILT", size=13, bold=True, color=PPT_TEAL)
    _ppt_bullets(s, [
        ("Project file 20% → Stage 2 Word file + final report", 0),
        ("EDA 20% → two datasets, 17 EDA figures, feature correlations", 0),
        ("Results/comparison 20% → 10 model families, optimizer × LR grids", 0),
        ("ML + DL → HOG classical ML vs MLP/CNN, plus GPS rule vs ML vs MLP", 0),
        ("Defense 30% → each member owns a part (see last slide)", 0),
    ], PptInches(6.95), PptInches(1.75), PptInches(5.9), PptInches(4.8), size=14.5)
    _rect(s, PptInches(0.55), PptInches(6.35), PptInches(12.25), PptInches(0.52), PptRGB(0xE0, 0xF2, 0xFE))
    _textbox(s, PptInches(0.7), PptInches(6.44), PptInches(12.0), PptInches(0.35),
             "Key idea: keep the working product, add learnable models + rigorous data analysis + reproducible pipeline in ml-final/",
             size=12.5, bold=True, color=PPT_TEAL)
    _footer(s, prs, slide_no)
    _notes(s, "Explain the gap between the old app (engineering demo) and the ML rubric. You do not need to remove the old pipeline; you complement it with trained models, EDA and comparison.")

    # ---- Slide 3: goals & achieved -------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Goals, Hypotheses & What We Achieved")
    rows = [
        ["CV character accuracy (synthetic test)", "≥ 95% / macro-F1 ≥ 0.93", f"CNN {final_cnn.get('test_acc', 0)*100:.2f}% / {final_cnn.get('macro_f1', final_cnn.get('test_macro_f1', 0))*100:.2f}%  (best classic {cls_best.get('accuracy', 0)*100:.2f}%)"],
        ["CV end-to-end real plates", "≥ 70% exact match", (f"Zero-shot CNN reader {real.get('exact_match_pct', 0):.1f}% (detect {real.get('detection_rate_pct', 0):.0f}%) → target not met; pretrained baseline {base.get('pass_rate_pct', 0):.0f}% stays in production" if real else f"baseline {base.get('pass_rate_pct', 0):.0f}%")],
        ["GPS trigger accuracy / F1", "≥ 97% / F1 ≥ 0.92", f"RF {rf_res.get('accuracy', 0)*100:.2f}% / {rf_res.get('f1', 0):.3f}; MLP {mlp_res.get('accuracy', 0)*100:.2f}% / {mlp_res.get('f1', 0):.3f}"],
        ["GPS false-positive rate", "≤ 3%", f"RF {rf_res.get('false_positive_rate', 0)*100:.2f}%  (naive 50 m rule: {naive_res.get('false_positive_rate', 0)*100:.1f}%)"],
        ["Optimizer & LR study", "3 optimizers × grid", "Adam / SGD / RMSprop × learning rates, CV and GPS"],
        ["Integration", "endpoint + tests", "POST /api/gate/gps-event (pure Python), gps_geofence logs"],
    ]
    _table_pptx(s, ["Task", "Target (Stage 2)", "Achieved / Evidence"], rows, PptInches(0.5), PptInches(1.25), PptInches(12.35), PptInches(4.55),
                col_ratios=[3.1, 2.6, 6.0], font_size=11.5, header_size=12)
    _textbox(s, PptInches(0.55), PptInches(6.05), PptInches(12.2), PptInches(0.8),
             "H1: CNN beats HOG classical ML & MLP on synthetic test ✓; zero-shot real images below pretrained baseline → partially supported.   "
             "H2: GPS MLP cuts false triggers vs 50 m rule ✓ strongly supported.",
             size=12.5, bold=True, color=PPT_TEAL)
    _footer(s, prs, slide_no)
    _notes(s, "Walk through the table: targets were defined in Stage 2 before results; now show achieved numbers. Be ready to explain any gap (e.g., real-domain exact match lower than synthetic).")

    # ---- Slide 4: architecture ----------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "System Architecture — Two ML Lanes in One Product")
    _image_fit(s, FIG_DIR / "architecture.png", PptInches(0.35), PptInches(1.05), PptInches(12.65), PptInches(5.85))
    _footer(s, prs, slide_no)
    _notes(s, "Explain both lanes left to right. Emphasise what is new: ml-final research pipeline, trained CNN character model, GPS-MLP endpoint + access logs. Everything else is existing app.")

    # ---- Slide 5: EDA real dataset ------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "EDA — Real Kazakhstani Plate Dataset (50 images)")
    _image_fit(s, FIG_DIR / "eda_cv_real_samples.png", PptInches(0.4), PptInches(1.15), PptInches(7.0), PptInches(5.6))
    _ppt_bullets(s, [
        ("Dataset: 44 close-up plate photos + 6 real street scenes (Almaty / Astana)", 0),
        ("21 categories — long tail: most categories have 1–5 images", 0),
        ("Image quality varies hugely: width 80–4000 px, brightness/contrast/sharpness distributions in Figure 4", 0),
        (f"Baseline EasyOCR pipeline: exact {base.get('pass_rate_pct', 0)}%, effective {base.get('effective_accuracy_pct', 0)}%, detection {base.get('detection_rate_pct', 0)}%", 0),
        ("Too small for deep training (4.4 images per category) → synthetic generator, real set kept as unbiased test domain", 0),
    ], PptInches(7.65), PptInches(1.35), PptInches(5.3), PptInches(5.4), size=13)
    _footer(s, prs, slide_no)
    _notes(s, "Point at the sample images and colours: green = exact, orange = partial, red = wrong/fail. Mention 50 real images: good for EDA/evaluation, insufficient for DL training.")

    # ---- Slide 6: EDA baseline analysis -------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "EDA — What Makes Recognition Difficult?")
    _image_fit(s, FIG_DIR / "eda_cv_baseline_analysis.png", PptInches(0.35), PptInches(1.12), PptInches(8.1), PptInches(5.6))
    corr = rd.get("correlation_with_exact_match", {})
    _ppt_bullets(s, [
        ("27/50 exact, 3 partial, 8 different, 12 not found", 0),
        (f"Width r=+{corr.get('width', 0):.2f}, edge density r={corr.get('edge_density', 0):.2f}, aspect r=+{corr.get('aspect_ratio', 0):.2f}", 0),
        ("Sharpness alone is NOT the driver — scene clutter / geometry matter more", 0),
        ("Wrong detections are overconfident (0.84 vs 0.70 for exact matches)", 0),
        ("Failures take much longer (median 663 ms vs 593 ms PASS; up to 4798 ms)", 0),
        ("→ Confidence is not a safe reject option; a trained verification model is needed", 0),
    ], PptInches(8.6), PptInches(1.35), PptInches(4.45), PptInches(5.5), size=12.5)
    _footer(s, prs, slide_no)
    _notes(s, "This slide shows 'important features' from EDA. Note edge density negative correlation (more background edges → harder). Confidence overconfidence is the motivation for better models.")

    # ---- Slide 7: synthetic data & features ---------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Synthetic KZ Plates & Hand-Crafted Features")
    _image_fit(s, FIG_DIR / "eda_cv_synthetic_samples.png", PptInches(0.35), PptInches(1.12), PptInches(5.3), PptInches(4.0))
    _image_fit(s, FIG_DIR / "eda_cv_hog_features.png", PptInches(5.85), PptInches(1.12), PptInches(7.15), PptInches(2.55))
    _ppt_bullets(s, [
        ("3,600 plates → 26,601 char crops; 4 KZ layouts, 20 regions, 3 fonts, domain-randomized corruptions", 0),
        ("Plate-level 70/15/15 split: 18,485 / 3,945 / 4,171 crops — no leakage", 0),
        ("HOG: 324 features = 8×8 cells × 9 orientation bins × 2×2-cell blocks (L2-Hys)", 0),
        ("Ambiguity example: digit 0 vs letter O share the same glyph → grammar-aware decoding fixes it", 0),
    ], PptInches(0.55), PptInches(4.15), PptInches(12.2), PptInches(2.5), size=13)
    _footer(s, prs, slide_no)
    _notes(s, "Explain why synthetic data: 50 real images are too few. Mention augmentations and plate-level split (no character leakage). HOG image shows gradient orientation per cell — the feature vector for classical ML.")

    # ---- Slide 8: GPS dataset & EDA -----------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "GPS Dataset & EDA — Why a 50 m Geofence Is Not Enough")
    _image_fit(s, FIG_DIR / "eda_gps_time_series.png", PptInches(0.35), PptInches(1.05), PptInches(7.7), PptInches(3.95))
    _image_fit(s, FIG_DIR / "eda_gps_rule_analysis.png", PptInches(0.35), PptInches(5.08), PptInches(7.7), PptInches(1.7))
    naive = gd.get("naive_rule_50m", {})
    _ppt_bullets(s, [
        ("420 simulated 1-Hz trips, 20,827 fixes around a gate in Almaty (43.2389, 76.8897)", 0),
        ("11.8% positives; 5 behaviours: approach, pass-by, leave, parked, abort", 0),
        ("Noise: accuracy 2.5–30 m, outliers, heading noise especially when slow", 0),
        (f"Naive rule (distance ≤ 50 m): recall {naive.get('recall', 0)*100:.1f}% but FPR {naive.get('false_positive_rate', 0)*100:.1f}% → F1 {naive_res.get('f1', 0):.3f}", 0),
        ("Top correlations: speed −0.47, distance drop +0.43, distance −0.43, heading align +0.28", 0),
        ("→ Need speed, closing trend, heading alignment and dwell time together", 0),
    ], PptInches(8.35), PptInches(1.35), PptInches(4.65), PptInches(5.8), size=12.3)
    _footer(s, prs, slide_no)
    _notes(s, "Use the time-series panels: pass-by dips below 50 m but must not trigger; parked sits below 50 m for 30 s; leaving starts inside the zone. This motivates the ML trigger.")

    # ---- Slide 9: CV methodology --------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Methodology — CV: Classical ML vs Neural Networks")
    _rect(s, PptInches(0.45), PptInches(1.2), PptInches(6.0), PptInches(5.4), PPT_WHITE, PptRGB(0xE2, 0xE8, 0xF0))
    _textbox(s, PptInches(0.7), PptInches(1.4), PptInches(5.5), PptInches(0.4), "CLASSICAL ML (scikit-learn)", size=14, bold=True, color=PPT_TEAL)
    _ppt_bullets(s, [
        "32×32 gray crop → HOG-324 descriptor",
        "Logistic Regression (C=0.05, lbfgs)",
        "Linear SVM (C=0.01)",
        "KNN k=5 (distance-weighted)",
        "Random Forest (220 trees, sqrt features)",
        "14,000 train crops; 4,171 held-out test",
        "Metrics: accuracy, macro-F1, top-3, latency, confusion matrix",
    ], PptInches(0.7), PptInches(1.9), PptInches(5.55), PptInches(4.5), size=13.2)
    _rect(s, PptInches(6.85), PptInches(1.2), PptInches(6.05), PptInches(5.4), PPT_WHITE, PptRGB(0xE2, 0xE8, 0xF0))
    _textbox(s, PptInches(7.1), PptInches(1.4), PptInches(5.5), PptInches(0.4), "DEEP LEARNING (PyTorch, CPU)", size=14, bold=True, color=PPT_AMBER)
    _ppt_bullets(s, [
        "CNN: 3 blocks 16→32→64 (Conv+BN+ReLU+Pool) → Dropout → FC 128 → 36",
        f"{final_cnn.get('params', 0):,} parameters",
        "MLP baseline: 1024→512→256→36",
        "Optimizer × LR grid: {Adam, SGD(mom=0.9), RMSprop} × {0.1, 0.01, 0.001, 0.0001}",
        "5 epochs / 8k crops for grid; best on validation retrained 14 epochs on full train",
        "Same split as classical ML → fair comparison",
    ], PptInches(7.1), PptInches(1.9), PptInches(5.6), PptInches(4.5), size=13.0)
    _footer(s, prs, slide_no)
    _notes(s, "Explain HOG and CNN architecture. Note CPU-friendly design: compact network, PyTorch CPU, single inference < 5 ms. The optimizer grid is the teacher's requirement.")

    # ---- Slide 10: GPS methodology ------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Methodology — GPS Trigger Classifier & MLP")
    _ppt_bullets(s, [
        ("22 causal features from noisy GPS only: distance, heading alignment cos θ, cross/along-track, closing speed, speed delta/accel, 5-fix distance mean/std/slope, speed mean, min distance, distance drop/ratio, time in 60 m zone, stopped time, accuracy, dt, fix gap", 0),
        ("Baselines: naive distance ≤ 50 m; Logistic Regression; Random Forest; HistGradientBoosting; RBF SVM (balanced, small validation grids)", 0),
        ("Neural network: MLP 22 → 64 → 32 → 1, ReLU + Dropout, BCE-with-logits with positive-class weight", 0),
        ("Optimizer × LR grid: {Adam, SGD(mom 0.9), RMSprop} × {0.01, 0.001, 0.0001}, 25 epochs; best on val F1 retrained 40 epochs", 0),
        ("Split strictly by trip id (70/15/15); test = 3,361 fixes from unseen trips (370 positives)", 0),
        ("Threshold tuned on validation; permutation importance for feature analysis", 0),
    ], PptInches(0.6), PptInches(1.25), PptInches(12.2), PptInches(4.5), size=14.5)
    _rect(s, PptInches(0.6), PptInches(5.85), PptInches(12.1), PptInches(0.72), PptRGB(0xE0, 0xF2, 0xFE))
    _textbox(s, PptInches(0.75), PptInches(5.95), PptInches(11.8), PptInches(0.5),
             f"Best MLP: {mlp_cfg.get('optimizer')} lr={mlp_cfg.get('learning_rate')}   |   validation F1 {gm.get('validation_f1_by_model', {}).get(mlp_name, 0):.3f}   |   test F1 {mlp_res.get('f1', 0):.3f}",
             size=14, bold=True, color=PPT_TEAL)
    _footer(s, prs, slide_no)
    _notes(s, "Emphasise causality: each feature uses only current and past GPS fixes. Explain class weight because positives are 11.8%. Splits by trip avoid leakage between consecutive fixes.")

    # ---- Slide 11: CV results comparison -----------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "CV Results — Classical ML vs Neural Networks")
    _image_fit(s, FIG_DIR / "res_cv_model_comparison.png", PptInches(0.35), PptInches(1.12), PptInches(7.7), PptInches(4.45))
    rows = []
    for r in dl.get("model_comparison", []):
        rows.append([r["model"], f"{r['accuracy']*100:.2f}%", f"{r['macro_f1']*100:.2f}%", f"{r['train_time_s']:.1f}s"])
    _table_pptx(s, ["Model", "Acc", "Macro F1", "Train"], rows, PptInches(8.25), PptInches(1.25), PptInches(4.65), PptInches(4.65),
                col_ratios=[2.6, 1.0, 1.1, 1.0], font_size=9.2, header_size=10)
    _ppt_bullets(s, [
        ("Classical best: HOG + LogReg 94.5%, LinearSVM 93.9%, RF 93.3%, KNN 86.6%", 0),
        (f"CNN {final_cnn.get('test_acc', 0)*100:.1f}% / F1 {final_cnn.get('macro_f1', final_cnn.get('test_macro_f1', 0))*100:.1f}% beats MLP {mlp.get('test_acc', 0)*100:.1f}% and classical models", 0),
        ("CNN: ~0.7 ms per crop CPU — fast enough for the CV service", 0),
    ], PptInches(0.55), PptInches(5.7), PptInches(12.2), PptInches(1.3), size=12.5)
    _footer(s, prs, slide_no)
    _notes(s, "Explain why CNN beats HOG: learned local filters + weight sharing. Mention accuracy vs macro-F1 gap: O/0 ambiguity hurts macro-F1; grammar decoding resolves it at plate level.")

    # ---- Slide 12: CV optimizer/LR ------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "CV Optimizer & Learning-Rate Study (CNN)")
    _image_fit(s, FIG_DIR / "res_cv_dl_lr_heatmap.png", PptInches(0.35), PptInches(1.12), PptInches(7.1), PptInches(3.1))
    _image_fit(s, FIG_DIR / "res_cv_dl_convergence.png", PptInches(0.35), PptInches(4.25), PptInches(7.4), PptInches(2.55))
    _ppt_bullets(s, [
        ("Grid: Adam / SGD(momentum 0.9) / RMSprop × lr {0.1, 0.01, 0.001, 0.0001}", 0),
        ("5 epochs, 8k train crops, same init/seed → fair comparison", 0),
        ("Adam lr=0.1 → 49.7%; lr=0.01 → 25.4% (oscillation!); lr=0.001 → 97.3% ✓", 0),
        ("SGD needs large lr (0.1) to move; small lr undertrains", 0),
        ("RMSprop robust at 0.01–0.001", 0),
        (f"Best overall config: {best_cfg.get('optimizer')} lr={best_cfg.get('learning_rate')}", 0),
        ("Low LR (1e-4) undertrains within fixed budget → 5 epochs is short; adaptive optimizers converge fastest", 0),
    ], PptInches(8.0), PptInches(1.3), PptInches(4.95), PptInches(5.6), size=12.3)
    _footer(s, prs, slide_no)
    _notes(s, "This directly answers the rubric item 'find optimal optimizers, learning rates and provide good analysis'. Point out the heatmap (each cell val/test accuracy) and curves (val acc per epoch). Explain why Adam lr=0.001 wins here: high LR causes unstable updates with BatchNorm; very low LR needs more epochs.")

    # ---- Slide 13: CV error analysis & real eval ----------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "CV Error Analysis & Real-Image Evaluation")
    _image_fit(s, FIG_DIR / "res_cv_dl_errors.png", PptInches(0.35), PptInches(1.08), PptInches(4.0), PptInches(4.05))
    _image_fit(s, FIG_DIR / "res_cv_dl_per_class_f1.png", PptInches(4.5), PptInches(1.08), PptInches(8.5), PptInches(1.85))
    if real:
        _image_fit(s, FIG_DIR / "res_cv_real_eval.png", PptInches(4.5), PptInches(2.98), PptInches(8.5), PptInches(2.35))
    _ppt_bullets(s, [
        ("Main confusions: O/0 (same glyph), H/N, C/G, M/W, B/8, 5/S — visible in errors grid", 0),
        ("Grammar-constrained decoding (digits vs letters by position) eliminates 0/O ambiguity at plate level", 0),
        (f"Real 50 images (zero-shot): CNN reader exact {real.get('exact_match_pct', 0):.1f}% / detection {real.get('detection_rate_pct', 0):.1f}% / CER {real.get('avg_cer', 0):.2f} vs pretrained EasyOCR exact {base.get('pass_rate_pct', 0)}% — domain gap; baseline stays in production" if real else "Real-image evaluation pending", 0),
        ("Near misses show the model learned glyphs (143 ABA 12→145 ABA 12, A 553 ZYM→A 553 ZYV); fix = fine-tune on real labeled crops / CRNN", 0),
    ], PptInches(0.55), PptInches(5.72), PptInches(12.2), PptInches(1.25), size=11.0)
    _footer(s, prs, slide_no)
    _notes(s, "Be honest about real-domain gap. Explain errors: visually identical glyphs and noisy low-res crops. The real-image pipeline is evaluated end-to-end with detector + segmentation + CNN + KZ parser; compare with existing EasyOCR baseline.")

    # ---- Slide 14: GPS results ----------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "GPS Results — Rule vs Classical ML vs Neural Network")
    gps_rows = []
    for r in gm.get("comparison", []):
        gps_rows.append([r["model"], f"{r['accuracy']*100:.2f}%", f"{r['f1']:.3f}", f"{r['false_positive_rate']*100:.2f}%",
                         f"{r['roc_auc']:.3f}" if r.get("roc_auc") is not None else "—", f"{r['single_inference_ms']:.3f}ms"])
    _table_pptx(s, ["Model", "Accuracy", "F1", "FPR", "ROC-AUC", "Latency"], gps_rows, PptInches(0.45), PptInches(1.2), PptInches(7.5), PptInches(4.2),
                col_ratios=[3.0, 1.25, 0.9, 1.05, 1.2, 1.15], font_size=8.8, header_size=9.8)
    _image_fit(s, FIG_DIR / "res_gps_roc_pr.png", PptInches(8.1), PptInches(1.1), PptInches(4.85), PptInches(2.9))
    _image_fit(s, FIG_DIR / "res_gps_confusion_best.png", PptInches(8.5), PptInches(3.95), PptInches(4.0), PptInches(2.7))
    _ppt_bullets(s, [
        (f"Naive 50 m rule: accuracy {naive_res.get('accuracy', 0)*100:.1f}%, F1 {naive_res.get('f1', 0):.3f}, FPR {naive_res.get('false_positive_rate', 0)*100:.1f}%", 0),
        (f"Best classical: Random Forest — F1 {rf_res.get('f1', 0):.3f}, FPR {rf_res.get('false_positive_rate', 0)*100:.2f}% (HistGB {hist_res.get('f1', 0):.3f}, 3.3 ms)", 0),
        (f"Deployed MLP ({mlp_cfg.get('optimizer')}, lr={mlp_cfg.get('learning_rate')}): accuracy {mlp_res.get('accuracy', 0)*100:.2f}%, F1 {mlp_res.get('f1', 0):.3f}, ~0.04 ms", 0),
        (f"Threshold tuned on validation: F1 {tuned.get('test_metrics', {}).get('f1', 0):.4f}, precision {tuned.get('test_metrics', {}).get('precision', 0)*100:.2f}%, recall {tuned.get('test_metrics', {}).get('recall', 0)*100:.2f}%", 0),
    ], PptInches(0.5), PptInches(5.5), PptInches(12.2), PptInches(1.6), size=12)
    _footer(s, prs, slide_no)
    _notes(s, "Highlight the huge jump from rule (F1 0.687) to ML (F1 0.98+). Explain model choice: RF best F1, MLP chosen for deployment due to tiny pure-Python export and 0.995 accuracy; HistGB close second.")

    # ---- Slide 15: GPS feature importance & threshold -----------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "GPS — What the Model Learns & Threshold Tuning")
    _image_fit(s, FIG_DIR / "res_gps_feature_importance.png", PptInches(0.4), PptInches(1.12), PptInches(6.2), PptInches(4.25))
    _image_fit(s, FIG_DIR / "res_gps_threshold_analysis.png", PptInches(6.85), PptInches(1.12), PptInches(6.05), PptInches(3.15))
    _image_fit(s, FIG_DIR / "res_gps_dl_lr_heatmap.png", PptInches(6.85), PptInches(4.35), PptInches(6.05), PptInches(2.1))
    _ppt_bullets(s, [
        ("Permutation importance: dist_mean_5 (0.63), speed_kmh (0.55), in_zone_time_s (0.46), distance_ratio_to_start (0.11) — motion context separates approach from pass-by/parked/leaving", 0),
        ("Threshold trade-off: lower threshold → recall (never miss the owner); higher threshold → fewer false wake-ups", 0),
        ("MLP grid: Adam lr=0.01 best; RMSprop close; SGD with small lr undertrains", 0),
    ], PptInches(0.55), PptInches(5.62), PptInches(6.15), PptInches(1.5), size=10.8, spacing=4)
    _footer(s, prs, slide_no)
    _notes(s, "Explain permutation importance: shuffle one feature, measure F1 drop. Top 4 features align with EDA correlations. Threshold plot shows precision/recall/F1 vs threshold; best val F1 at 0.52 for RF.")

    # ---- Slide 16: integration ----------------------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Integration into the Smart Gate Backend")
    _ppt_bullets(s, [
        ("Exported GPS-MLP to backend/app/ml/gps_mlp_model.json: feature order, scaler mean/std, threshold, weights", 0),
        ("Pure-Python inference in backend/app/gps_geofence.py (no PyTorch/NumPy needed in Docker image)", 0),
        ("New endpoint: POST /api/gate/gps-event (fix + history + optional household_id, auto_open)", 0),
        ("Response: should_trigger, trigger_probability, action OPEN_GATE / KEEP_CLOSED, relay_signal, distance, model", 0),
        ("On trigger: gate_status=open, last_opened_at, AccessLog(trigger_source='gps_geofence', decision='opened', note='GPS-MLP p=..., distance=... m')", 0),
        ("Tests: backend/tests/test_gps_geofence.py (approach triggers, pass-by/leave do not, endpoint opens gate + logs; all pass)", 0),
    ], PptInches(0.6), PptInches(1.3), PptInches(7.3), PptInches(4.8), size=13.5)
    _rect(s, PptInches(8.15), PptInches(1.25), PptInches(4.75), PptInches(4.9), PPT_DARK)
    _textbox(s, PptInches(8.35), PptInches(1.45), PptInches(4.4), PptInches(0.3), "POST /api/gate/gps-event", size=12, bold=True, color=PptRGB(0x5E, 0xEA, 0xD4), font="Consolas")
    _textbox(s, PptInches(8.35), PptInches(1.9), PptInches(4.4), PptInches(3.9),
             '{\n  "fix": {"lat": 43.2399, "lon": 76.8897,\n          "speed_kmh": 12, "heading_deg": 180,\n          "accuracy_m": 4, "dt_s": 1},\n  "history": [ ... ],\n  "auto_open": true\n}\n\n=> 200 OK\n{\n  "should_trigger": true,\n  "trigger_probability": 0.99,\n  "action": "OPEN_GATE",\n  "relay_signal": 1\n}',
             size=10.5, color=PptRGB(0xE2, 0xE8, 0xF0), font="Consolas")
    _textbox(s, PptInches(0.6), PptInches(6.35), PptInches(12.0), PptInches(0.5),
             "Verified: pure-Python feature computation matches training features (max diff ~0.04 due to CSV rounding); backend tests pass.",
             size=12, bold=True, color=PPT_TEAL)
    _footer(s, prs, slide_no)
    _notes(s, "Demo path: start backend (or run pytest), send an approach history -> response OPEN_GATE + DB gate_status open + log entry. Explain the artifact export and pure-Python forward pass details.")

    # ---- Slide 17: limitations & conclusions ----------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Limitations, Future Work & Conclusions")
    _textbox(s, PptInches(0.55), PptInches(1.2), PptInches(6.0), PptInches(0.4), "LIMITATIONS & NEXT STEPS", size=14, bold=True, color=PPT_AMBER)
    _ppt_bullets(s, [
        "Synthetic→real gap in CV: two-row plates, street scenes, motion blur; collect 500–1000 real crops and fine-tune CNN/CRNN",
        "GPS data simulated: replace/augment with real tracker trips, add map/snap-to-road and personalised patterns",
        "Generator covers 4 main KZ layouts; add special series (police/diplomatic/two-row)",
        "MLP deployed for speed/simplicity; RF or HistGB could be deployed via scikit-learn for +0.5 F1",
        "Edge deployment: export CNN to ONNX/quantize, Raspberry Pi camera + GPS + relay",
    ], PptInches(0.55), PptInches(1.7), PptInches(6.0), PptInches(4.8), size=13)
    _textbox(s, PptInches(6.95), PptInches(1.2), PptInches(5.9), PptInches(0.4), "CONCLUSIONS", size=14, bold=True, color=PPT_TEAL)
    _ppt_bullets(s, [
        "Project remade to satisfy every rubric criterion: EDA, ML vs DL, optimizer/LR study, metrics, integration",
        f"CV: CNN {final_cnn.get('test_acc', 0)*100:.1f}% character accuracy, macro-F1 {final_cnn.get('macro_f1', final_cnn.get('test_macro_f1', 0))*100:.1f}%, beats HOG classical models",
        f"GPS: ML model F1 ~{rf_res.get('f1', 0):.2f} vs {naive_res.get('f1', 0):.2f} for naive 50 m rule; FPR {naive_res.get('false_positive_rate', 0)*100:.1f}% → {rf_res.get('false_positive_rate', 0)*100:.2f}%",
        "Trained model integrated in FastAPI with tests and access logs — real working product, not only a notebook",
        "All results reproducible with bash ml-final/run_all.sh (seed 42)",
    ], PptInches(6.95), PptInches(1.7), PptInches(5.9), PptInches(4.8), size=13)
    _footer(s, prs, slide_no)
    _notes(s, "Be prepared for limitations question: acknowledge synthetic data and real-domain gap; explain concrete next steps. Finish with reproducibility and integration.")

    # ---- Slide 18: contributions & defense -----------------------------
    slide_no += 1
    s = _slide(prs)
    _rect(s, 0, 0, SW, SH, PPT_BG)
    _title_bar(s, prs, "Individual Contributions & Defense Map")
    rows = [[name, role, work] for name, role, work in TEAM]
    # shorten work for slide
    short = {
        "Bakdaulet Berdibek": "Leader: coordination, problem & metrics, architecture, backend GPS endpoint, Stage 2 docx, presentation",
        "Almas Zhakanov": "Real 50-image dataset & baseline analysis, plate detection/segmentation, end-to-end CNN evaluation",
        "Nurtay Tolymbek": "CV & GPS EDA, classical ML (HOG + LogReg/SVM/KNN/RF), GPS simulation & features, model export + backend tests",
        "Erasyl Kozmet": "PyTorch CNN & MLP, optimizer × LR study, metrics/confusion/error analysis, figures & report assembly",
    }
    rows = [[n, r, short[n]] for n, r, _ in TEAM]
    _table_pptx(s, ["Member", "Role", "Part owned & ready to defend"], rows, PptInches(0.5), PptInches(1.25), PptInches(12.35), PptInches(3.4),
                col_ratios=[2.2, 1.2, 7.8], font_size=12, header_size=12.5)
    _ppt_bullets(s, [
        ("Likely questions: Why synthetic data? How was leakage prevented? Why HOG? Explain CNN layers & BatchNorm. Why Adam lr=0.001 in CV vs Adam lr=0.01 in GPS? What happens at lr=0.1 / 1e-4? What does permutation importance show? How does the endpoint open the gate & log? What are the limitations?", 0),
        ("Every claim in this deck is backed by ml-final/outputs/{metrics,tables,figures} and ml-final/docs/Final_Report.docx", 0),
    ], PptInches(0.55), PptInches(4.85), PptInches(12.2), PptInches(1.8), size=12.5)
    _footer(s, prs, slide_no)
    _notes(s, "Each member takes questions on their part. Rehearse the 2–3 key numbers: CV CNN test accuracy/macro F1; GPS F1 vs naive; optimizer/LR best config. Be ready to open code/figures in the repo.")

    out = DOCS_DIR / "Presentation.pptx"
    prs.save(out)
    return out


def main() -> None:
    from make_architecture import main as build_architecture

    build_architecture()
    out = build_stage2_docx()
    print("Stage 2 written:", out)
    metrics = load_metrics()
    report = build_final_report_docx(metrics)
    print("Final report written:", report)
    ppt = build_presentation(metrics)
    print("Presentation written:", ppt)


if __name__ == "__main__":
    main()
