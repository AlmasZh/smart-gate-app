from datetime import datetime, timedelta, timezone
import logging
import secrets

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import create_access_token, get_current_user, hash_password, verify_password
from app.config import settings
from app.database import get_db
from app.email_service import send_two_factor_email
from app.models import EmailTwoFactorCode, Household, User
from app.schemas import (
    AuthResponse,
    LoginChallengeResponse,
    LoginRequest,
    RegisterRequest,
    ResendTwoFactorRequest,
    TwoFactorToggleRequest,
    UserResponse,
    VerifyTwoFactorRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])


def _to_user_response(user: User, household_name: str) -> UserResponse:
    return UserResponse(
        id=user.id,
        household_id=user.household_id,
        household_name=household_name,
        full_name=user.full_name,
        email=user.email,
        role=user.role,
        two_factor_enabled=bool(user.two_factor_enabled),
        global_two_factor_enabled=bool(settings.TWO_FACTOR_ENABLED),
        created_at=user.created_at,
    )


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    if not domain:
        return email
    if len(local) <= 2:
        masked_local = local[0] + "***"
    else:
        masked_local = local[0] + "***" + local[-1]
    return f"{masked_local}@{domain}"


def _issue_two_factor_challenge(user: User, db: Session) -> LoginChallengeResponse:
    """Create a 6-digit email 2FA challenge for the user and deliver it."""
    now = datetime.now(timezone.utc)
    db.query(EmailTwoFactorCode).filter(
        EmailTwoFactorCode.user_id == user.id,
        EmailTwoFactorCode.used_at.is_(None),
    ).update({"used_at": now}, synchronize_session=False)

    code = f"{secrets.randbelow(1_000_000):06d}"
    challenge_token = secrets.token_urlsafe(32)
    expires_at = now + timedelta(minutes=settings.TWO_FACTOR_EXPIRE_MINUTES)

    challenge = EmailTwoFactorCode(
        user_id=user.id,
        challenge_token=challenge_token,
        code_hash=hash_password(code),
        expires_at=expires_at,
    )
    db.add(challenge)

    try:
        delivery_mode = send_two_factor_email(
            to_email=user.email,
            full_name=user.full_name,
            code=code,
            expire_minutes=settings.TWO_FACTOR_EXPIRE_MINUTES,
        )
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to send 2FA verification email to %s: %s", user.email, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to send verification email. Check SMTP configuration.",
        )

    db.commit()

    masked = _mask_email(user.email)
    message = (
        f"A 6-digit verification code was sent to {masked}."
        if delivery_mode == "smtp"
        else f"A 6-digit verification code was generated for {masked} (check backend logs if SMTP is not configured)."
    )
    return LoginChallengeResponse(
        requires_2fa=True,
        challenge_token=challenge_token,
        email=masked,
        expires_in_seconds=settings.TWO_FACTOR_EXPIRE_MINUTES * 60,
        message=message,
    )


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    """Create a new homeowner account and household."""
    normalized_email = payload.email.strip().lower()
    if db.query(User).filter(User.email == normalized_email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    household = Household(name=payload.house_name.strip() or "My Smart Home")
    db.add(household)
    db.flush()

    user = User(
        household_id=household.id,
        full_name=payload.full_name.strip(),
        email=normalized_email,
        password_hash=hash_password(payload.password),
        role="owner",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    db.refresh(household)

    token = create_access_token(user.id, household.id)
    return AuthResponse(
        access_token=token,
        user=_to_user_response(user, household.name),
    )


@router.post("/login", response_model=AuthResponse | LoginChallengeResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    """Verify email & password and send an email 2FA code when 2FA is enabled."""
    normalized_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == normalized_email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if not settings.TWO_FACTOR_ENABLED or not user.two_factor_enabled:
        token = create_access_token(user.id, user.household_id)
        return AuthResponse(
            access_token=token,
            user=_to_user_response(user, user.household.name),
        )

    return _issue_two_factor_challenge(user, db)


@router.post("/verify-2fa", response_model=AuthResponse)
def verify_two_factor(payload: VerifyTwoFactorRequest, db: Session = Depends(get_db)):
    """Verify the email 2FA code and return the access token."""
    record = (
        db.query(EmailTwoFactorCode)
        .filter(EmailTwoFactorCode.challenge_token == payload.challenge_token)
        .first()
    )
    if not record or record.used_at is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or already used verification session. Please sign in again.",
        )

    now = datetime.now(timezone.utc)
    if _ensure_utc(record.expires_at) <= now:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Verification code has expired. Please request a new code or sign in again.",
        )

    if record.attempts >= settings.TWO_FACTOR_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many incorrect verification attempts. Please sign in again.",
        )

    cleaned_code = payload.code.strip().replace(" ", "")
    if not cleaned_code.isdigit() or len(cleaned_code) != 6 or not verify_password(cleaned_code, record.code_hash):
        record.attempts += 1
        db.commit()
        if record.attempts >= settings.TWO_FACTOR_MAX_ATTEMPTS:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many incorrect verification attempts. Please sign in again.",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid verification code.",
        )

    record.used_at = now
    db.commit()

    user = record.user
    token = create_access_token(user.id, user.household_id)
    return AuthResponse(
        access_token=token,
        user=_to_user_response(user, user.household.name),
    )


@router.post("/resend-2fa", response_model=LoginChallengeResponse)
def resend_two_factor(payload: ResendTwoFactorRequest, db: Session = Depends(get_db)):
    """Resend a fresh 6-digit email 2FA code for an active login challenge."""
    record = (
        db.query(EmailTwoFactorCode)
        .filter(
            EmailTwoFactorCode.challenge_token == payload.challenge_token,
            EmailTwoFactorCode.used_at.is_(None),
        )
        .first()
    )
    if not record:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Verification session is no longer active. Please sign in again.",
        )

    return _issue_two_factor_challenge(record.user, db)


@router.get("/me", response_model=UserResponse)
def me(current_user: User = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return _to_user_response(current_user, current_user.household.name)


@router.patch("/2fa", response_model=UserResponse)
def update_two_factor_setting(
    payload: TwoFactorToggleRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Enable or disable email-based 2FA for the currently signed-in user."""
    current_user.two_factor_enabled = payload.enabled
    db.commit()
    db.refresh(current_user)
    return _to_user_response(current_user, current_user.household.name)
