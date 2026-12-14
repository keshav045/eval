"""Strict SMTP Email OTP login, workspace recovery, and persistent session endpoints."""

from __future__ import annotations

from hashlib import sha256

from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import AuthRepository, OtpAuthRepository
from backend.app.database.session import get_db
from backend.app.schemas import (
    AuthMeResponse,
    AuthStatusResponse,
    IdentityContext,
    OtpRequestPayload,
    OtpRequestResponse,
    OtpVerifyPayload,
    OtpVerifyResponse,
    UserProfileResponse,
)
from backend.app.security.authentication import (
    SlidingWindowRateLimiter,
    check_rate_limit,
    extract_bearer_or_api_key,
    get_current_identity,
)
from backend.app.security.otp_mailer import (
    OtpDeliveryFailedError,
    OtpDeliveryUnavailableError,
    is_smtp_configured,
    send_otp_email,
)


router = APIRouter(prefix="/v1/auth", tags=["authentication"])

otp_request_limiter = SlidingWindowRateLimiter()
otp_verify_limiter = SlidingWindowRateLimiter()


async def _enforce_otp_rate_limit(
    settings: Settings, limiter: SlidingWindowRateLimiter, key: str, limit_rpm: int
) -> None:
    allowed, retry_after = await run_in_threadpool(check_rate_limit, settings, limiter, key, limit_rpm)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
            detail={
                "error": "RATE_LIMIT_EXCEEDED",
                "message": "Too many OTP attempts. Please wait before trying again.",
            },
        )


@router.get("/status", response_model=AuthStatusResponse)
async def auth_status(settings: Settings = Depends(get_settings)) -> AuthStatusResponse:
    return AuthStatusResponse(
        smtp_configured=is_smtp_configured(settings),
        allow_dev_quick_login=settings.app_env in {"development", "test"},
        allow_legacy_workspace_registration=settings.allow_legacy_workspace_registration,
    )


@router.post("/otp/request", response_model=OtpRequestResponse)
async def request_otp(
    payload: OtpRequestPayload,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> OtpRequestResponse:
    normalized_email = OtpAuthRepository.normalize_email(payload.email)
    client_ip = request.client.host if request.client else "unknown"
    email_key = sha256(normalized_email.encode()).hexdigest()
    await _enforce_otp_rate_limit(settings, otp_request_limiter, f"otp:request:ip:{client_ip}", max(settings.otp_request_rpm * 2, 10))
    await _enforce_otp_rate_limit(settings, otp_request_limiter, f"otp:request:email:{email_key}", settings.otp_request_rpm)

    repo = OtpAuthRepository(db)
    existing_user = repo.get_user_by_email(normalized_email)
    if existing_user is None and not settings.can_register(normalized_email):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "REGISTRATION_DISABLED",
                "message": "New workspace signups are disabled by the administrator.",
            },
        )
    if existing_user is not None and not existing_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "ACCOUNT_DISABLED", "message": "This user account is disabled."},
        )

    if not is_smtp_configured(settings):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "SMTP_UNCONFIGURED",
                "message": (
                    "SMTP email delivery is not configured. Set SMTP_HOST, SMTP_PORT, "
                    "SMTP_USERNAME, SMTP_PASSWORD, and SMTP_FROM_EMAIL in GuardAI/.env."
                ),
            },
        )

    challenge, code = repo.create_otp_challenge(
        email=normalized_email,
        ttl_seconds=settings.otp_ttl_seconds,
        max_attempts=settings.otp_max_attempts,
    )
    try:
        await send_otp_email(
            to_email=normalized_email,
            code=code,
            ttl_seconds=settings.otp_ttl_seconds,
            settings=settings,
        )
    except OtpDeliveryUnavailableError as exc:
        repo.discard_challenge(challenge.id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "SMTP_UNCONFIGURED", "message": str(exc)},
        ) from exc
    except OtpDeliveryFailedError as exc:
        repo.discard_challenge(challenge.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": "EMAIL_DELIVERY_FAILED", "message": str(exc)},
        ) from exc

    return OtpRequestResponse(
        challenge_id=challenge.id,
        email=normalized_email,
        expires_in_seconds=settings.otp_ttl_seconds,
        is_existing_user=existing_user is not None,
        message="A 6-digit verification code has been sent to your email.",
    )


@router.post("/otp/verify", response_model=OtpVerifyResponse)
async def verify_otp(
    payload: OtpVerifyPayload,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> OtpVerifyResponse:
    normalized_email = OtpAuthRepository.normalize_email(payload.email)
    client_ip = request.client.host if request.client else "unknown"
    email_key = sha256(normalized_email.encode()).hexdigest()
    await _enforce_otp_rate_limit(settings, otp_verify_limiter, f"otp:verify:ip:{client_ip}", 30)
    await _enforce_otp_rate_limit(settings, otp_verify_limiter, f"otp:verify:email:{email_key}", 15)

    repo = OtpAuthRepository(db)
    ok, reason = repo.verify_otp_challenge(
        email=normalized_email,
        code=payload.code,
        challenge_id=payload.challenge_id,
    )
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": reason, "message": "Invalid, expired, or locked verification code."},
        )

    if repo.get_user_by_email(normalized_email) is None and not settings.can_register(normalized_email):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "REGISTRATION_DISABLED",
                "message": "New workspace signups are disabled by the administrator.",
            },
        )

    try:
        user, app, session_obj, raw_session, is_new_user = repo.get_or_create_user_and_session(
            email=normalized_email,
            organization_name=payload.organization_name,
            project_name=payload.project_name,
            session_ttl_days=settings.session_ttl_days,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "ACCOUNT_DISABLED", "message": str(exc)},
        ) from exc

    return OtpVerifyResponse(
        session_token=raw_session,
        expires_at=session_obj.expires_at,
        user=UserProfileResponse(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            tenant_id=user.tenant_id,
            default_application_id=user.default_application_id,
            role=user.role,
        ),
        tenant_id=user.tenant_id,
        application_id=app.id,
        is_new_user=is_new_user,
    )


@router.get("/me", response_model=AuthMeResponse)
async def get_me(
    identity: IdentityContext = Depends(get_current_identity),
    db: Session = Depends(get_db),
) -> AuthMeResponse:
    if identity.key_id.startswith("ses_"):
        user = AuthRepository(db).get_user_by_session_id(identity.key_id)
        return AuthMeResponse(
            user_id=identity.user_id,
            email=user.email if user else identity.user_id,
            tenant_id=identity.tenant_id,
            application_id=identity.application_id,
            role=identity.role,
            auth_type="session",
        )
    return AuthMeResponse(
        user_id=identity.user_id,
        email=None,
        tenant_id=identity.tenant_id,
        application_id=identity.application_id,
        role=identity.role,
        auth_type="api_key",
    )


@router.post("/logout")
async def logout(
    raw_token: str = Depends(extract_bearer_or_api_key),
    db: Session = Depends(get_db),
) -> dict[str, bool]:
    revoked = False
    if raw_token.startswith("ga_ses_"):
        revoked = OtpAuthRepository(db).revoke_session(raw_token)
    return {"logged_out": True, "session_revoked": revoked}
