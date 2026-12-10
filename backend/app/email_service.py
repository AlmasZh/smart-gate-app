from email.message import EmailMessage
import logging
import smtplib

from app.config import settings

logger = logging.getLogger(__name__)


def send_two_factor_email(
    to_email: str,
    full_name: str,
    code: str,
    expire_minutes: int,
) -> str:
    """Send a 6-digit email 2FA code via SMTP, or log it when SMTP is unconfigured."""
    if not settings.SMTP_HOST.strip():
        logger.warning(
            "[2FA] SMTP_HOST is not configured. Verification code for %s: %s (expires in %d min)",
            to_email,
            code,
            expire_minutes,
        )
        return "console"

    sender = settings.SMTP_FROM_EMAIL.strip() or settings.SMTP_USERNAME.strip() or "noreply@smartgate.local"
    msg = EmailMessage()
    msg["Subject"] = "Your Smart Gate 2FA Verification Code"
    msg["From"] = sender
    msg["To"] = to_email

    msg.set_content(
        f"Hello {full_name},\n\n"
        f"Your Smart Gate verification code is: {code}\n\n"
        f"This code expires in {expire_minutes} minutes. "
        "If you did not try to sign in, you can safely ignore this email.\n"
    )
    msg.add_alternative(
        f"""\
<html>
  <body style="font-family: Arial, sans-serif; color: #0f172a; line-height: 1.5;">
    <h2 style="margin-bottom: 8px;">Smart Gate Verification Code</h2>
    <p>Hello {full_name},</p>
    <p>Enter this 6-digit code to finish signing in:</p>
    <div style="font-size: 28px; font-weight: bold; letter-spacing: 6px; padding: 14px 20px; background: #f1f5f9; border-radius: 10px; display: inline-block; margin: 12px 0;">
      {code}
    </div>
    <p style="font-size: 13px; color: #475569;">
      This code expires in {expire_minutes} minutes. If you did not try to sign in, please ignore this email.
    </p>
  </body>
</html>
""",
        subtype="html",
    )

    if settings.SMTP_USE_SSL:
        with smtplib.SMTP_SSL(settings.SMTP_HOST.strip(), settings.SMTP_PORT, timeout=10) as server:
            if settings.SMTP_USERNAME and settings.SMTP_PASSWORD:
                server.login(settings.SMTP_USERNAME.strip(), settings.SMTP_PASSWORD.strip())
            server.send_message(msg)
    else:
        with smtplib.SMTP(settings.SMTP_HOST.strip(), settings.SMTP_PORT, timeout=10) as server:
            if settings.SMTP_USE_TLS:
                server.starttls()
            if settings.SMTP_USERNAME and settings.SMTP_PASSWORD:
                server.login(settings.SMTP_USERNAME.strip(), settings.SMTP_PASSWORD.strip())
            server.send_message(msg)

    return "smtp"
