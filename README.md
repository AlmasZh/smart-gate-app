# Smart Gate Automation App

Web application for the **IoT-Based Smart Gate Automation System Integrating Computer Vision and GPS Location**.

## Structure

- `backend/` — FastAPI + SQLAlchemy + PostgreSQL + Gemini 3.5 Flash-Lite AI helper (multi-stage Dockerfile)
- `frontend/` — React + Vite + Tailwind CSS + Nginx proxy (multi-stage Dockerfile)
- `docker-compose.yml` — Runs PostgreSQL, FastAPI backend, and React frontend

## Quick Start with Docker

1. Optional: copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `JWT_SECRET`.
2. Build and start all services:
   ```bash
   docker compose up --build
   ```
3. Open `http://localhost` in your browser (API docs available at `http://localhost:8000/docs`).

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
