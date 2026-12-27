# Smart Gate ML Final Remake — IT1-2307

Machine Learning 2 final project remake of the **IoT-Based Smart Gate Automation System Integrating Computer Vision and GPS Location**.

This folder turns the course project into a complete ML final submission:

| Deliverable | Location |
|---|---|
| Stage 2 topic definition (≤ 3 pages, no achieved results) | [`docs/Stage2_Topic_Definition.docx`](docs/Stage2_Topic_Definition.docx) |
| Final report (EDA, methodology, results, discussion) | [`docs/Final_Report.docx`](docs/Final_Report.docx) |
| Defense presentation (18 slides + speaker notes) | [`docs/Presentation.pptx`](docs/Presentation.pptx) |
| EDA + result figures | [`outputs/figures/`](outputs/figures) |
| Metrics JSON | [`outputs/metrics/`](outputs/metrics) |
| Tables CSV | [`outputs/tables/`](outputs/tables) |
| Trained models | [`outputs/models/`](outputs/models) + `backend/app/ml/gps_mlp_model.json` |

## Team (Group IT1-2307)

- **Bakdaulet Berdibek** (leader) — coordination, problem definition & metrics, architecture, backend GPS endpoint, Stage 2 docx, presentation
- **Almas Zhakanov** — real 50-image dataset & baseline analysis, plate detection/segmentation, end-to-end CNN evaluation
- **Nurtay Tolymbek** — CV & GPS EDA, classical ML (HOG + LogReg / LinearSVM / KNN / RF), GPS simulation & features, model export, backend verification
- **Erasyl Kozmet** — PyTorch CNN & MLP, optimizer × learning-rate study, metrics/confusion/error analysis, figures & report

## Key Results

### Computer Vision — Kazakhstani plate character recognition (36 classes, 32×32 crops)

| Model | Test accuracy | Macro-F1 | Train time |
|---|---|---|---|
| Logistic Regression (HOG-324) | 94.53% | 92.09% | 55.2 s |
| Linear SVM (HOG-324) | 93.93% | 91.13% | 42.3 s |
| Random Forest (HOG-324) | 93.33% | 90.56% | 18.7 s |
| KNN k=5 (HOG-324) | 86.55% | 82.17% | 0.1 s |
| MLP (PyTorch, Adam lr=0.001) | 96.31% | 95.08% | 16.0 s |
| **CNN (PyTorch, Adam lr=0.001)** | **98.47%** | **97.44%** | 107.1 s |

- Optimizer × learning-rate grid: **Adam / SGD(momentum 0.9) / RMSprop × {0.1, 0.01, 0.001, 0.0001}**. Best config **Adam lr=0.001**; very high LRs destabilize training, SGD needs larger LR, low LRs undertrain within the fixed budget.
- Real 50-image end-to-end zero-shot evaluation of the synthetic-trained CNN + KZ grammar reader: detection 80.0%, exact 6.0%, CER 0.562 — **honest negative transfer** vs the existing pretrained EasyOCR baseline (exact 54.0%, CER 0.317). The pretrained pipeline stays in production; fine-tuning on real labeled crops is the next step.

### GPS Location — geofence trigger (`should_trigger`, held-out test trips, 3,361 fixes)

| Model | Accuracy | F1 | FPR | ROC-AUC |
|---|---|---|---|---|
| Naive rule (distance ≤ 50 m) | 90.09% | 0.687 | 11.00% | 0.983 |
| Logistic Regression | 99.40% | 0.974 | 0.64% | 0.9998 |
| Random Forest | **99.70%** | **0.986** | **0.07%** | 0.9999 |
| HistGradientBoosting | 99.64% | 0.984 | 0.13% | 0.9999 |
| RBF SVM | 98.54% | 0.938 | 1.64% | 0.9998 |
| MLP (Adam lr=0.01) — deployed | 99.52% | 0.978 | 0.33% | 0.9998 |

- 420 synthetic 1-Hz trips (20,827 fixes) around an Almaty gate: approach / pass-by / leave / parked / abort; target positives 11.8%; split by trip 70/15/15.
- Feature importance: `dist_mean_5` (0.63), `speed_kmh` (0.55), `in_zone_time_s` (0.46), `distance_ratio_to_start` (0.11).
- MLP optimizer × LR grid: Adam / SGD / RMSprop × {0.01, 0.001, 0.0001}; best **Adam lr=0.01**.
- Integration: `POST /api/gate/gps-event` runs the exported MLP with pure Python (no PyTorch/NumPy in the backend image), returns `should_trigger`/`action`/`relay_signal`, sets the gate open and writes an `access_logs` event with `trigger_source = gps_geofence`. Tests: `backend/tests/test_gps_geofence.py` (4 passed).

## Reproduce Everything

Requirements: WSL2 Ubuntu, Python 3.12. Environment used: `.venv-ml` at repo root (`torch 2.16.0+cpu`, `scikit-learn 1.10`, `opencv 5.1`, `pandas 3.1`, `matplotlib 3.11`, `python-docx`, `python-pptx`, `open-image-models[onnx]` for YOLOv9 detection).

```bash
cd ~/smart-gate-app
bash ml-final/run_all.sh
```

Pipeline order:

1. `cv_synthetic.py` — generates 3,600 synthetic KZ plates → 26,601 character crops (plate-level 70/15/15 split, seed 42)
2. `cv_eda.py` — real 50-image EDA + baseline analysis + synthetic dataset EDA + HOG visualization
3. `cv_classical_ml.py` — HOG-324 features + LogReg / LinearSVM / KNN / RandomForest
4. `cv_deep_learning.py` — CNN optimizer × learning-rate grid (12 runs), MLP ablation, final CNN (saves `cv_char_cnn_best.pt`)
5. `gps_simulate.py` — 420 synthetic GPS trips → `data/gps_dataset.csv`
6. `gps_eda.py` — GPS map/time-series/feature/correlation/naive-rule EDA
7. `gps_models.py` — naive rule vs LogReg/RF/HistGB/SVM vs MLP (optimizer × LR grid), threshold tuning, permutation importance, exports `gps_mlp_model.json`
8. `cv_real_eval.py` — YOLOv9 ONNX detector + OpenCV segmentation + CNN + KZ grammar on the 50 real images
9. `make_architecture.py` + `build_docs.py` — architecture figure, Stage 2 docx, final report docx, presentation pptx

Backend tests (after copying `outputs/models/gps_mlp_model.json` to `backend/app/ml/`):

```bash
cd ~/smart-gate-app/backend
../.venv-ml/bin/python -m pytest tests/test_gps_geofence.py -q
```

## Datasets

- **Real KZ plates:** `number-plate-cv-demo/dataset/` — 50 annotated real images (44 close-ups across 20 categories + 6 street vehicles from Almaty/Astana).
- **Synthetic KZ plates:** generated in-repo (reproducible, seed 42), 4 layouts, 20 regions, 3 fonts, domain randomization.
- **Synthetic GPS:** generated in-repo around `43.238949, 76.889709` (Almaty), 5 behaviours, realistic noise/outliers. Real home GPS logs are private; synthetic data keeps the pipeline reproducible and privacy-safe.

## Key Figures

- EDA: `outputs/figures/eda_cv_*.png`, `eda_gps_*.png`
- Results: `outputs/figures/res_cv_*.png`, `res_gps_*.png`, `architecture.png`
- Confusion matrices, optimizer/LR heatmaps, convergence curves, ROC/PR curves, feature importance, threshold analysis.

## Notes

- Teacher's Stage 2 requires the Word file to be shared via OneDrive URL with `z.momynkulov@iitu.edu.kz` — upload `docs/Stage2_Topic_Definition.docx` and use the sharing steps from the teacher's document.
- The teacher's group sheet allows up to 3 people; the team list here has 4 members (as provided by the group). Check this with the instructor before submitting the group sheet.
