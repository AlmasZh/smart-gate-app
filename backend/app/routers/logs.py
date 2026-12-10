from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.models import AccessLog, User
from app.schemas import AccessLogResponse

router = APIRouter(prefix="/api/logs", tags=["logs"])


@router.get("", response_model=list[AccessLogResponse])
def list_access_logs(
    source: Optional[str] = Query(default=None, description="Filter by trigger_source"),
    search: Optional[str] = Query(default=None, description="Search by person, car, or plate"),
    limit: int = Query(default=100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return gate access logs showing who opened the gate, which car, and when."""
    query = db.query(AccessLog).filter(AccessLog.household_id == current_user.household_id)

    if source and source != "all":
        query = query.filter(AccessLog.trigger_source == source)

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        query = query.filter(
            or_(
                AccessLog.actor_name.ilike(pattern),
                AccessLog.plate_number.ilike(pattern),
                AccessLog.vehicle_label.ilike(pattern),
            )
        )

    return query.order_by(AccessLog.created_at.desc()).limit(limit).all()
