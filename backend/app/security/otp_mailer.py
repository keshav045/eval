"""Strict SMTP email delivery for 6-digit login OTP verification codes."""

from __future__ import annotations

import asyncio
from email.message import EmailMessage
import smtplib
import ssl

from backend.app.config import Settings, get_settings


class OtpDeliveryUnavailableError(RuntimeError):
    """Raised when SMTP email settings are missing or incomplete."""


class OtpDeliveryFailedError(RuntimeError):
    """Raised when the configured SMTP server fails to accept or deliver the OTP email."""


def is_smtp_configured(settings: Settings | None = None) -> bool:
    """Return True only when required SMTP settings are properly populated."""
    cfg = settings or get_settings()
    host = (cfg.smtp_host or "").strip()
    sender = (cfg.smtp_from_email or cfg.smtp_username or "").strip()
    if not host or not sender:
        return False
    username = (cfg.smtp_username or "").strip()
    if username:
        secret = cfg.smtp_password.get_secret_value().strip() if cfg.smtp_password else ""
        if not secret:
            return False
    return True


def _send_otp_email_sync(
    *,
    to_email: str,
    code: str,
    ttl_seconds: int,
    settings: Settings,
) -> None:
    if not is_smtp_configured(settings):
        raise OtpDeliveryUnavailableError(
            "SMTP email delivery is not configured. Set SMTP_HOST, SMTP_PORT, SMTP_USERNAME, "
            "SMTP_PASSWORD, and SMTP_FROM_EMAIL in .env."
        )

    host = (settings.smtp_host or "").strip()
    sender = (settings.smtp_from_email or settings.smtp_username or "").strip()
    username = (settings.smtp_username or "").strip()
    password = settings.smtp_password.get_secret_value() if settings.smtp_password else ""
    ttl_minutes = max(1, ttl_seconds // 60)

    msg = EmailMessage()
    msg["Subject"] = "Your GuardAI Verification Code"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(
        f"Your GuardAI one-time sign-in code is: {code}\n\n"
        f"This code expires in {ttl_minutes} minutes.\n"
        "If you did not request this sign-in, you can safely ignore this email."
    )

    try:
        ssl_ctx = ssl.create_default_context()
        if settings.smtp_use_ssl:
            with smtplib.SMTP_SSL(
                host, settings.smtp_port, timeout=settings.smtp_timeout_seconds, context=ssl_ctx
            ) as client:
                if username:
                    client.login(username, password)
                client.send_message(msg)
        else:
            with smtplib.SMTP(host, settings.smtp_port, timeout=settings.smtp_timeout_seconds) as client:
                if settings.smtp_use_tls:
                    client.starttls(context=ssl_ctx)
                if username:
                    client.login(username, password)
                client.send_message(msg)
    except (smtplib.SMTPException, OSError) as exc:
        raise OtpDeliveryFailedError(f"SMTP email delivery failed: {type(exc).__name__}") from exc


async def send_otp_email(
    *,
    to_email: str,
    code: str,
    ttl_seconds: int,
    settings: Settings | None = None,
) -> None:
    """Deliver a 6-digit OTP email strictly via configured SMTP without blocking the event loop."""
    cfg = settings or get_settings()
    await asyncio.to_thread(
        _send_otp_email_sync,
        to_email=to_email,
        code=code,
        ttl_seconds=ttl_seconds,
        settings=cfg,
    )
