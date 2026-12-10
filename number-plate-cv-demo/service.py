from contextlib import asynccontextmanager
import json
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
import numpy as np

from smart_gate.gate_access import SmartGateController
from smart_gate.plate_reader import PlateReader

plate_reader: Optional[PlateReader] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize the EasyOCR PlateReader once on service startup."""
    global plate_reader
    plate_reader = PlateReader(languages=["en"], use_gpu=False)
    yield
    plate_reader = None


app = FastAPI(
    title="Smart Gate CV Recognition Service",
    version="0.1.0",
    description="Computer Vision ALPR microservice for Kazakhstani license plates.",
    lifespan=lifespan,
)


def _parse_whitelist(raw_whitelist: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """Parse optional whitelist JSON array or comma-separated plate string."""
    if raw_whitelist is None:
        return None

    stripped = raw_whitelist.strip()
    if stripped == "":
        return []

    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid whitelist JSON: {exc}",
            ) from exc

        if not isinstance(data, list):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Whitelist JSON must be an array.",
            )

        parsed: List[Dict[str, Any]] = []
        for item in data:
            if isinstance(item, str) and item.strip():
                parsed.append({"plate": item.strip(), "owner": "Authorized Vehicle", "role": "resident"})
            elif isinstance(item, dict) and item.get("plate"):
                parsed.append(item)
        return parsed

    return [
        {"plate": p.strip(), "owner": "Authorized Vehicle", "role": "resident"}
        for p in stripped.split(",")
        if p.strip()
    ]


@app.get("/health")
def health_check():
    """Health check endpoint for Docker and backend service discovery."""
    return {
        "status": "ok",
        "service": "number-plate-cv-service",
        "model_loaded": plate_reader is not None,
    }


@app.post("/recognize")
async def recognize_plate(
    file: UploadFile = File(...),
    whitelist: Optional[str] = Form(default=None),
):
    """Recognize a license plate from an uploaded image in memory and evaluate gate access."""
    if plate_reader is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CV model is not initialized yet.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )

    np_buffer = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode uploaded file as a valid image.",
        )

    authorized_plates = _parse_whitelist(whitelist)
    gate = SmartGateController(authorized_plates=authorized_plates)

    plate_result = await run_in_threadpool(plate_reader.read_plate, image)
    decision = gate.evaluate_access(plate_result)
    access_granted = decision.get("status") == "ACCESS_GRANTED"

    return {
        "success": bool(plate_result.get("success", False)),
        "access_granted": access_granted,
        "status": decision.get("status"),
        "action": decision.get("action"),
        "relay_signal": decision.get("relay_signal", 0),
        "plate": plate_result.get("plate"),
        "normalized": plate_result.get("normalized"),
        "format_type": plate_result.get("format_type"),
        "region_code": plate_result.get("region_code"),
        "region_name": plate_result.get("region_name"),
        "confidence": plate_result.get("confidence", 0.0),
        "owner": decision.get("owner"),
        "vehicle_label": decision.get("vehicle_label"),
        "message": decision.get("message"),
        "processing_time_ms": plate_result.get("processing_time_ms", 0.0),
    }
