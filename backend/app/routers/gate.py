from datetime import datetime, timezone
import json
from typing import Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile, status
import httpx
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import settings
from app.database import get_db
from app.kz_plates import parse_kz_plate
from app.models import AccessLog, Household, LicensePlate, User
from app.schemas import (
    AccessLogResponse,
    CVGateEventRequest,
    CVGateEventResponse,
    CVTestResponse,
    GateOpenRequest,
    GateStatusResponse,
)

MAX_TEST_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

router = APIRouter(prefix="/api/gate", tags=["gate"])


@router.get("/status", response_model=GateStatusResponse)
def get_gate_status(current_user: User = Depends(get_current_user)):
    """Return the current gate state for the user's household."""
    household = current_user.household
    return GateStatusResponse(
        household_id=household.id,
        household_name=household.name,
        gate_status=household.gate_status,
        last_opened_at=household.last_opened_at,
    )


@router.post("/open", response_model=AccessLogResponse)
def open_gate(
    payload: GateOpenRequest = GateOpenRequest(),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Trigger gate opening from the main administration page and log the event."""
    household = current_user.household
    now = datetime.now(timezone.utc)

    plate: Optional[LicensePlate] = None
    if payload.plate_id is not None:
        plate = (
            db.query(LicensePlate)
            .filter(
                LicensePlate.id == payload.plate_id,
                LicensePlate.household_id == household.id,
            )
            .first()
        )
        if not plate:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Selected plate not found.")

    household.gate_status = "open"
    household.last_opened_at = now

    log_entry = AccessLog(
        household_id=household.id,
        user_id=current_user.id,
        plate_id=plate.id if plate else None,
        actor_name=current_user.full_name,
        plate_number=plate.plate_number if plate else None,
        vehicle_label=plate.vehicle_label if plate else None,
        trigger_source="manual_button",
        decision="opened",
        note=payload.note.strip() if payload.note else "Opened via Admin Dashboard button",
        created_at=now,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)
    return log_entry


@router.post("/close", response_model=GateStatusResponse)
def close_gate(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mark the gate as closed."""
    household = current_user.household
    household.gate_status = "closed"
    db.commit()
    db.refresh(household)
    return GateStatusResponse(
        household_id=household.id,
        household_name=household.name,
        gate_status=household.gate_status,
        last_opened_at=household.last_opened_at,
    )


@router.post("/cv-event", response_model=CVGateEventResponse)
def cv_camera_event(
    payload: CVGateEventRequest,
    x_cv_api_key: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    """Integration endpoint for the external Computer Vision (ALPR) service.

    Validates the recognized Kazakhstan plate against active household plates,
    logs the event, and returns relay_signal (1 = open, 0 = locked).
    """
    if settings.CV_API_KEY and x_cv_api_key != settings.CV_API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid CV API key.")

    if payload.household_id is not None:
        household = db.query(Household).filter(Household.id == payload.household_id).first()
    else:
        household = db.query(Household).order_by(Household.id.asc()).first()

    if not household:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No household configured.")

    try:
        parsed = parse_kz_plate(payload.plate_number)
        normalized = parsed.normalized
        region_name = parsed.region_name
    except ValueError:
        normalized = payload.plate_number.strip().upper()
        region_name = None

    matched_plate = (
        db.query(LicensePlate)
        .filter(
            LicensePlate.household_id == household.id,
            LicensePlate.plate_number == normalized,
            LicensePlate.is_active.is_(True),
        )
        .first()
    )

    now = datetime.now(timezone.utc)
    conf_note = f"Camera: {payload.camera_id or 'gate-cam-1'}"
    if payload.confidence is not None:
        conf_note += f" (conf {payload.confidence:.0%})"

    if matched_plate:
        household.gate_status = "open"
        household.last_opened_at = now
        log_entry = AccessLog(
            household_id=household.id,
            plate_id=matched_plate.id,
            actor_name=matched_plate.owner_name or "CV Camera",
            plate_number=matched_plate.plate_number,
            vehicle_label=matched_plate.vehicle_label,
            trigger_source="cv_camera",
            decision="opened",
            note=conf_note,
            created_at=now,
        )
        db.add(log_entry)
        db.commit()
        return CVGateEventResponse(
            access_granted=True,
            relay_signal=1,
            normalized_plate=matched_plate.plate_number,
            region_name=matched_plate.region_name or region_name,
            vehicle_label=matched_plate.vehicle_label,
            message=f"Access granted for {matched_plate.plate_number}.",
        )

    log_entry = AccessLog(
        household_id=household.id,
        actor_name="CV Camera",
        plate_number=normalized,
        vehicle_label=None,
        trigger_source="cv_camera",
        decision="denied",
        note=f"Unregistered plate. {conf_note}",
        created_at=now,
    )
    db.add(log_entry)
    db.commit()
    return CVGateEventResponse(
        access_granted=False,
        relay_signal=0,
        normalized_plate=normalized,
        region_name=region_name,
        vehicle_label=None,
        message=f"Access denied for unregistered plate {normalized}.",
    )


@router.get("/cv-health")
async def cv_service_health(current_user: User = Depends(get_current_user)):
    """Check whether the external Computer Vision (ALPR) service is reachable."""
    cv_url = f"{settings.CV_SERVICE_URL.rstrip('/')}/health"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(cv_url)
            resp.raise_for_status()
            data = resp.json()
            return {"reachable": True, **data}
    except Exception as exc:
        return {"reachable": False, "status": "unavailable", "detail": str(exc)}


@router.post("/test-image", response_model=CVTestResponse)
async def test_plate_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Forward an uploaded image in memory to the CV service without storing anything."""
    filename = (file.filename or "upload.jpg").lower()
    content_type = (file.content_type or "").lower()
    if not content_type.startswith("image/") and not filename.endswith(ALLOWED_IMAGE_EXTENSIONS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a valid image file (JPG, PNG, WEBP, or BMP).",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(image_bytes) > MAX_TEST_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image size must not exceed 15 MB.",
        )

    active_plates = (
        db.query(LicensePlate)
        .filter(
            LicensePlate.household_id == current_user.household_id,
            LicensePlate.is_active.is_(True),
        )
        .all()
    )

    whitelist_payload = [
        {
            "plate": plate.plate_number,
            "owner": plate.owner_name or "Registered Owner",
            "vehicle_label": plate.vehicle_label,
            "role": "resident",
        }
        for plate in active_plates
    ]

    cv_url = f"{settings.CV_SERVICE_URL.rstrip('/')}/recognize"
    try:
        async with httpx.AsyncClient(timeout=settings.CV_SERVICE_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                cv_url,
                files={"file": (file.filename or "plate.jpg", image_bytes, file.content_type or "image/jpeg")},
                data={"whitelist": json.dumps(whitelist_payload)},
            )
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"CV recognition service is unreachable: {exc}",
        ) from exc

    if resp.status_code >= 400:
        detail = "CV recognition service failed to process the image."
        try:
            err_body = resp.json()
            if isinstance(err_body, dict) and err_body.get("detail"):
                detail = str(err_body["detail"])
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST if resp.status_code < 500 else status.HTTP_502_BAD_GATEWAY,
            detail=detail,
        )

    cv_data = resp.json()
    access_granted = bool(cv_data.get("access_granted", False))
    plate_detected = cv_data.get("plate")
    cv_status = cv_data.get("status") or ("ACCESS_GRANTED" if access_granted else "ACCESS_DENIED")
    vehicle_label = cv_data.get("vehicle_label")
    owner_name = cv_data.get("owner") if access_granted else None

    if access_granted and plate_detected:
        message = f"Access is given! Opening gate (test)... Recognized plate {plate_detected}."
    elif plate_detected:
        message = f"Access denied. Plate {plate_detected} is not in your household's active Number Plates list."
    else:
        message = "Access denied. No valid Kazakhstan license plate was detected in the image."

    return CVTestResponse(
        access_granted=access_granted,
        status=cv_status,
        relay_signal=int(cv_data.get("relay_signal", 1 if access_granted else 0)),
        plate_detected=plate_detected,
        region_name=cv_data.get("region_name"),
        format_type=cv_data.get("format_type"),
        vehicle_label=vehicle_label,
        owner_name=owner_name,
        confidence=float(cv_data.get("confidence", 0.0) or 0.0),
        processing_time_ms=float(cv_data.get("processing_time_ms", 0.0) or 0.0),
        message=message,
    )
