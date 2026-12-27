#!/usr/bin/env bash
# Reproduce the entire ML Final remake (EDA -> models -> report -> docx/pptx).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
PY="$REPO/.venv-ml/bin/python"

cd "$HERE/src"

echo "== 1/7 Generate synthetic KZ plate character dataset =="
"$PY" cv_synthetic.py

echo "== 2/7 CV EDA (real 50 images + synthetic overview) =="
"$PY" cv_eda.py

echo "== 3/7 CV classical ML (HOG: LogReg, LinearSVM, KNN, RandomForest) =="
"$PY" cv_classical_ml.py

echo "== 4/7 CV deep learning (CNN optimizer x LR grid, MLP, final CNN) =="
"$PY" cv_deep_learning.py

echo "== 5/7 GPS dataset + EDA =="
"$PY" gps_simulate.py
"$PY" gps_eda.py

echo "== 6/7 GPS models (rule vs classical vs MLP + optimizer/LR grid) =="
"$PY" gps_models.py
# Export the deployable GPS-MLP artifact into the FastAPI backend
mkdir -p "$REPO/backend/app/ml"
cp "$HERE/outputs/models/gps_mlp_model.json" "$REPO/backend/app/ml/gps_mlp_model.json"

echo "== 7/7 Optional real-image end-to-end evaluation + reports =="
if [ -f cv_real_eval.py ]; then "$PY" cv_real_eval.py || echo "cv_real_eval skipped/failed"; fi
"$PY" build_docs.py

echo "Done. Outputs: $HERE/outputs and $HERE/docs"
