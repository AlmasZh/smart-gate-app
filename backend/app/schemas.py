from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, EmailStr, Field


# --- Auth ---
class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)
    house_name: str = Field(default="My Smart Home", min_length=2, max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: int
    household_id: int
    household_name: str
    full_name: str
    email: EmailStr
    role: str
    two_factor_enabled: bool = True
    global_two_factor_enabled: bool = True
    created_at: datetime


class AuthResponse(BaseModel):
    requires_2fa: bool = False
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class TwoFactorToggleRequest(BaseModel):
    enabled: bool


class LoginChallengeResponse(BaseModel):
    requires_2fa: bool = True
    challenge_token: str
    email: str
    expires_in_seconds: int
    message: str


class VerifyTwoFactorRequest(BaseModel):
    challenge_token: str = Field(..., min_length=16, max_length=256)
    code: str = Field(..., min_length=6, max_length=10)


class ResendTwoFactorRequest(BaseModel):
    challenge_token: str = Field(..., min_length=16, max_length=256)


# --- Family ---
class FamilyMemberCreate(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class FamilyMemberResponse(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    role: str
    created_at: datetime

    model_config = {"from_attributes": True}


# --- License Plates ---
class LicensePlateCreate(BaseModel):
    plate_number: str = Field(..., min_length=4, max_length=32)
    vehicle_label: Optional[str] = Field(default=None, max_length=120)
    owner_name: Optional[str] = Field(default=None, max_length=120)


class LicensePlateToggle(BaseModel):
    is_active: bool


class LicensePlateResponse(BaseModel):
    id: int
    plate_number: str
    plate_format: str
    region_code: Optional[str]
    region_name: Optional[str]
    vehicle_label: Optional[str]
    owner_name: Optional[str]
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Gate ---
class GateStatusResponse(BaseModel):
    household_id: int
    household_name: str
    gate_status: str
    last_opened_at: Optional[datetime]


class GateOpenRequest(BaseModel):
    plate_id: Optional[int] = None
    note: Optional[str] = Field(default=None, max_length=255)


class CVGateEventRequest(BaseModel):
    plate_number: str = Field(..., min_length=3, max_length=32)
    household_id: Optional[int] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    camera_id: Optional[str] = Field(default="gate-cam-1", max_length=64)


class CVGateEventResponse(BaseModel):
    access_granted: bool
    relay_signal: int
    normalized_plate: Optional[str]
    region_name: Optional[str]
    vehicle_label: Optional[str]
    message: str


class CVTestResponse(BaseModel):
    access_granted: bool
    status: str
    relay_signal: int
    plate_detected: Optional[str] = None
    region_name: Optional[str] = None
    format_type: Optional[str] = None
    vehicle_label: Optional[str] = None
    owner_name: Optional[str] = None
    confidence: float = 0.0
    processing_time_ms: float = 0.0
    message: str


# --- Access Logs ---
class AccessLogResponse(BaseModel):
    id: int
    actor_name: str
    plate_number: Optional[str]
    vehicle_label: Optional[str]
    trigger_source: str
    decision: str
    note: Optional[str]
    created_at: datetime

    model_config = {"from_attributes": True}


# --- AI Helper ---
class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class AssistantChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    current_page: str = Field(default="/")
    history: list[ChatHistoryItem] = Field(default_factory=list)


class AssistantChatResponse(BaseModel):
    reply: str
    suggested_route: Optional[str] = None
    suggested_label: Optional[str] = None
    model_used: str
