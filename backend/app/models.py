from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Household(Base):
    """Represents a home / smart gate installation shared by family members."""

    __tablename__ = "households"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False, default="My Smart Home")
    gate_status = Column(String(20), nullable=False, default="closed")
    last_opened_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    users = relationship("User", back_populates="household", cascade="all, delete-orphan")
    plates = relationship("LicensePlate", back_populates="household", cascade="all, delete-orphan")
    logs = relationship("AccessLog", back_populates="household", cascade="all, delete-orphan")


class User(Base):
    """Homeowner or family member account."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    household_id = Column(Integer, ForeignKey("households.id", ondelete="CASCADE"), nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="owner")  # owner | member
    two_factor_enabled = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    household = relationship("Household", back_populates="users")
    added_plates = relationship("LicensePlate", back_populates="added_by")
    two_factor_codes = relationship("EmailTwoFactorCode", back_populates="user", cascade="all, delete-orphan")


class EmailTwoFactorCode(Base):
    """Temporary email-based 2FA verification code generated on login."""

    __tablename__ = "email_two_factor_codes"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    challenge_token = Column(String(128), unique=True, nullable=False, index=True)
    code_hash = Column(String(255), nullable=False)
    attempts = Column(Integer, nullable=False, default=0)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    user = relationship("User", back_populates="two_factor_codes")


class LicensePlate(Base):
    """Whitelisted Kazakhstan vehicle license plate."""

    __tablename__ = "license_plates"
    __table_args__ = (
        UniqueConstraint("household_id", "plate_number", name="uq_household_plate"),
    )

    id = Column(Integer, primary_key=True, index=True)
    household_id = Column(Integer, ForeignKey("households.id", ondelete="CASCADE"), nullable=False, index=True)
    added_by_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)

    plate_number = Column(String(32), nullable=False, index=True)
    plate_format = Column(String(32), nullable=False, default="2012_standard")
    region_code = Column(String(10), nullable=True)
    region_name = Column(String(120), nullable=True)
    vehicle_label = Column(String(120), nullable=True)
    owner_name = Column(String(120), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    household = relationship("Household", back_populates="plates")
    added_by = relationship("User", back_populates="added_plates")


class AccessLog(Base):
    """Audit log of every gate opening or access attempt."""

    __tablename__ = "access_logs"

    id = Column(Integer, primary_key=True, index=True)
    household_id = Column(Integer, ForeignKey("households.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    plate_id = Column(Integer, ForeignKey("license_plates.id", ondelete="SET NULL"), nullable=True)

    actor_name = Column(String(120), nullable=False)
    plate_number = Column(String(32), nullable=True)
    vehicle_label = Column(String(120), nullable=True)
    trigger_source = Column(String(32), nullable=False, default="manual_button")  # manual_button | cv_camera | gps_geofence
    decision = Column(String(20), nullable=False, default="opened")  # opened | denied
    note = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    household = relationship("Household", back_populates="logs")
