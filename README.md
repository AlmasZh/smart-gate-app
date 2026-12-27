# Smart Gate Automation App

Web application for the **IoT-Based Smart Gate Automation System Integrating Computer Vision and GPS Location**.

## Structure

- `backend/` — FastAPI + SQLAlchemy + PostgreSQL + Gemini 3.5 Flash-Lite AI helper (multi-stage Dockerfile)
- `frontend/` — React + Vite + Tailwind CSS + Nginx proxy (multi-stage Dockerfile), including `/test` CV upload page
- `number-plate-cv-demo/` — FastAPI Computer Vision (OpenCV + EasyOCR + Kazakhstan plate parser) microservice
- `docker-compose.yml` — Runs PostgreSQL, CV recognition service, FastAPI backend, and React frontend

## Quick Start with Docker

1. Optional: copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `JWT_SECRET`.
2. Build and start all services with one command:
   ```bash
   docker compose up
   ```
3. Open `http://localhost` in your browser (Backend docs at `http://localhost:8000/docs`, CV service docs at `http://localhost:8001/docs`).

## Machine Learning 2 Final Remake (Group IT1-2307)

The project was remade into a complete Machine Learning final submission. See [`ml-final/README.md`](ml-final/README.md) for details.

- **EDA** for the 50 annotated real Kazakhstani plates, a synthetic dataset of 3,600 plates (26.6k character crops), and 420 synthetic GPS trips (20.8k fixes).
- **Computer Vision models:** HOG classical ML (LogReg 94.5%, LinearSVM 93.9%, RF 93.3%, KNN 86.6%) vs PyTorch MLP (96.3%) vs **CNN (98.5%, macro-F1 97.4%)**; optimizer × learning-rate grid (Adam / SGD / RMSprop × 0.1 … 1e-4); end-to-end evaluation of the CNN reader on 50 real images (honest zero-shot domain-gap result).
- **GPS models:** naive 50 m rule (F1 0.687, FPR 11%) vs classical ML (Random Forest F1 0.986, FPR 0.07%) vs PyTorch MLP (F1 0.978, accuracy 99.5%, Adam lr=0.01); permutation importance and threshold tuning.
- **Integration:** trained GPS-MLP exported to `backend/app/ml/gps_mlp_model.json` and served by `POST /api/gate/gps-event` (pure-Python inference) — opens the gate and writes `gps_geofence` access logs. Tests: `backend/tests/test_gps_geofence.py`.
- **Documents:** [`ml-final/docs/Stage2_Topic_Definition.docx`](ml-final/docs/Stage2_Topic_Definition.docx), [`ml-final/docs/Final_Report.docx`](ml-final/docs/Final_Report.docx), [`ml-final/docs/Presentation.pptx`](ml-final/docs/Presentation.pptx).
- **Reproduce:** `bash ml-final/run_all.sh` (CPU, Python 3.12, seed 42).

## Computer Vision (CV) Service & `/test` Page

- Visit `/test` in the web app to upload a vehicle/plate image in memory. The backend forwards the image (without storing it) along with your household's active plates to the `cv-service` (`POST /recognize`) and returns whether access would be granted.

## Future Computer Vision (CV) Service Integration

When the Python/Raspberry Pi ALPR service detects a plate, it can call:

```http
POST /api/gate/cv-event
Content-Type: application/json

{
  "plate_number": "123 ABC 02",
  "confidence": 0.96,
  "camera_id": "gate-cam-1"
}
```

If the plate is registered and active, the backend opens the gate, logs the event, and returns:

```json
{
  "access_granted": true,
  "relay_signal": 1,
  "normalized_plate": "123 ABC 02",
  "region_name": "Almaty",
  "vehicle_label": "Toyota Camry",
  "message": "Access granted for 123 ABC 02."
}
```
