"""Render entry point for the dashboard and API on a single origin."""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import get_settings
from backend.app.main import app
from backend.app.security.otp_mailer import is_smtp_configured


settings = get_settings()
if settings.app_env != "production" or not settings.database_url.startswith("postgresql+psycopg://"):
    raise RuntimeError("Render requires APP_ENV=production and a PostgreSQL DATABASE_URL.")
if not settings.redis_url or not is_smtp_configured(settings):
    raise RuntimeError("Set REDIS_URL and SMTP delivery settings in Render.")
if settings.llm_provider == "groq" and not (
    settings.groq_api_key and settings.groq_api_key.get_secret_value().strip()
):
    raise RuntimeError("Set GROQ_API_KEY for the shared Groq gateway in Render.")

dashboard = Path(__file__).resolve().parents[2] / "frontend" / "dist"
app.mount("/assets", StaticFiles(directory=dashboard / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def dashboard_index() -> FileResponse:
    return FileResponse(
        dashboard / "index.html",
        headers={
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            ),
        },
    )
