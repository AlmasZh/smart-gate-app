"""GPS geofence event endpoint backed by the trained MLP trigger model."""
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.gps_geofence import predict_gps_trigger
from app.models import AccessLog, Household
from app.schemas import GPSGateEventRequest, GPSGateEventResponse

router = APIRouter(prefix="/api/gate", tags=["gps"])


@router.post("/gps-event", response_model=GPSGateEventResponse)
def gps_gate_event(
    payload: GPSGateEventRequest,
    x_gps_api_key: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    """Classify whether a GPS stream shows the homeowner approaching the gate.

    The MLP uses the last fixes (distance, heading alignment, closing speed,
    rolling distance slope, dwell time, accuracy...) to separate a real
    approach from passing by, leaving, parking nearby or aborting the approach.
    When a trigger is predicted and ``auto_open`` is true, the gate is marked
    open and the event is written to access logs with ``gps_geofence`` source.
    """
    if settings.GPS_API_KEY and x_gps_api_key != settings.GPS_API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid GPS API key.")

    current_fix = payload.fix.model_dump()
    history = [h.model_dump() for h in payload.history]
    pred = predict_gps_trigger(
        current_fix=current_fix,
        history=history,
        home_lat=settings.HOME_LAT,
        home_lon=settings.HOME_LON,
    )
    should_trigger = bool(pred["should_trigger"])
    prob = float(pred["trigger_probability"])
    distance_m = float(pred["distance_m"])
    action = "OPEN_GATE" if should_trigger else "KEEP_CLOSED"
    relay_signal = 1 if should_trigger else 0

    if should_trigger:
        message = (
            f"GPS approach detected (probability {prob:.2f}, {distance_m:.1f} m from gate). "
            "Opening gate and waking camera."
        )
    else:
        message = (
            f"No gate trigger (probability {prob:.2f}, {distance_m:.1f} m from gate). "
            "Vehicle is not classified as approaching the gate."
        )

    if should_trigger and payload.auto_open:
        if payload.household_id is not None:
            household = db.query(Household).filter(Household.id == payload.household_id).first()
        else:
            household = db.query(Household).order_by(Household.id.asc()).first()

        if household is None:
            message = (
                f"GPS approach detected (probability {prob:.2f}, {distance_m:.1f} m). "
                "Prediction only: no household configured for logging."
            )
        else:
            now = datetime.now(timezone.utc)
            household.gate_status = "open"
            household.last_opened_at = now
            db.add(
                AccessLog(
                    household_id=household.id,
                    user_id=None,
                    plate_id=None,
                    actor_name="GPS Geofence",
                    plate_number=None,
                    vehicle_label=None,
                    trigger_source="gps_geofence",
                    decision="opened",
                    note=f"GPS-MLP p={prob:.2f}, distance={distance_m:.1f} m",
                    created_at=now,
                )
            )
            db.commit()

    return GPSGateEventResponse(
        should_trigger=should_trigger,
        trigger_probability=round(prob, 4),
        threshold=float(pred["threshold"]),
        action=action,
        relay_signal=relay_signal,
        distance_m=round(distance_m, 2),
        speed_kmh=round(float(pred["speed_kmh"]), 2),
        model=str(pred["model"]),
        message=message,
    )
