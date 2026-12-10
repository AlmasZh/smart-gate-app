from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import get_current_user, hash_password
from app.database import get_db
from app.models import User
from app.schemas import FamilyMemberCreate, FamilyMemberResponse

router = APIRouter(prefix="/api/family", tags=["family"])


@router.get("", response_model=list[FamilyMemberResponse])
def list_family_members(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List all users belonging to the current household."""
    return (
        db.query(User)
        .filter(User.household_id == current_user.household_id)
        .order_by(User.created_at.asc())
        .all()
    )


@router.post("", response_model=FamilyMemberResponse, status_code=status.HTTP_201_CREATED)
def add_family_member(
    payload: FamilyMemberCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Add a new family member account to the current household."""
    normalized_email = payload.email.strip().lower()
    if db.query(User).filter(User.email == normalized_email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists.",
        )

    member = User(
        household_id=current_user.household_id,
        full_name=payload.full_name.strip(),
        email=normalized_email,
        password_hash=hash_password(payload.password),
        role="member",
    )
    db.add(member)
    db.commit()
    db.refresh(member)
    return member


@router.delete("/{member_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_family_member(
    member_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Remove a family member from the household."""
    if current_user.role != "owner":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the household owner can remove members.",
        )
    if member_id == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot remove your own account.",
        )

    member = (
        db.query(User)
        .filter(
            User.id == member_id,
            User.household_id == current_user.household_id,
        )
        .first()
    )
    if not member:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Family member not found.")

    db.delete(member)
    db.commit()
