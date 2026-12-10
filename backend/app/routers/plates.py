from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.kz_plates import parse_kz_plate
from app.models import LicensePlate, User
from app.schemas import LicensePlateCreate, LicensePlateResponse, LicensePlateToggle

router = APIRouter(prefix="/api/plates", tags=["plates"])


@router.get("", response_model=list[LicensePlateResponse])
def list_plates(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all Kazakhstan license plates registered for the user's household."""
    return (
        db.query(LicensePlate)
        .filter(LicensePlate.household_id == current_user.household_id)
        .order_by(LicensePlate.created_at.desc())
        .all()
    )


@router.post("", response_model=LicensePlateResponse, status_code=status.HTTP_201_CREATED)
def create_plate(
    payload: LicensePlateCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Validate and register a new Kazakhstan license plate."""
    try:
        parsed = parse_kz_plate(payload.plate_number)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    existing = (
        db.query(LicensePlate)
        .filter(
            LicensePlate.household_id == current_user.household_id,
            LicensePlate.plate_number == parsed.normalized,
        )
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Plate '{parsed.normalized}' is already registered.",
        )

    plate = LicensePlate(
        household_id=current_user.household_id,
        added_by_id=current_user.id,
        plate_number=parsed.normalized,
        plate_format=parsed.plate_format,
        region_code=parsed.region_code,
        region_name=parsed.region_name,
        vehicle_label=payload.vehicle_label.strip() if payload.vehicle_label else None,
        owner_name=(payload.owner_name.strip() if payload.owner_name else current_user.full_name),
        is_active=True,
    )
    db.add(plate)
    db.commit()
    db.refresh(plate)
    return plate


@router.patch("/{plate_id}", response_model=LicensePlateResponse)
def toggle_plate(
    plate_id: int,
    payload: LicensePlateToggle,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Enable or disable a registered license plate."""
    plate = (
        db.query(LicensePlate)
        .filter(
            LicensePlate.id == plate_id,
            LicensePlate.household_id == current_user.household_id,
        )
        .first()
    )
    if not plate:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plate not found.")

    plate.is_active = payload.is_active
    db.commit()
    db.refresh(plate)
    return plate


@router.delete("/{plate_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_plate(
    plate_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Remove a license plate from the household whitelist."""
    plate = (
        db.query(LicensePlate)
        .filter(
            LicensePlate.id == plate_id,
            LicensePlate.household_id == current_user.household_id,
        )
        .first()
    )
    if not plate:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plate not found.")

    db.delete(plate)
    db.commit()
