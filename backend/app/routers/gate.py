from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, status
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
    GateOpenRequest,
    GateStatusResponse,
)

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
