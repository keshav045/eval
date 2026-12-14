"""Central application settings for GuardAI."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "test", "integration", "production"] = "development"
    app_name: str = "GuardAI"
    app_version: str = "0.1.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Storage
    database_url: str = "sqlite:///./guardai.db"
    redis_url: str | None = None

    # Prompt classifier & model runtime
    prompt_classifier_backend: Literal["auto", "heuristic", "transformers", "onnx"] = "auto"
    prompt_model: str = "meta-llama/Llama-Prompt-Guard-2-22M"
    prompt_model_revision: str | None = None
    baseline_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    onnx_model_path: str | None = None
    model_device: str = "cpu"
    model_max_window_tokens: int = Field(default=512, ge=64, le=512)
    model_window_stride: int = Field(default=256, ge=32, le=512)
    model_max_chunks: int = Field(default=8, ge=1, le=32)
    model_concurrency_limit: int = Field(default=2, ge=1, le=16)
    model_allow_remote_download: bool = False
    detector_timeout_seconds: float = Field(default=5.0, gt=0.1, le=60.0)

    # Policy defaults
    review_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    block_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    enable_pii_scan: bool = True
    enable_secret_scan: bool = True
    fail_closed: bool = True
    log_raw_prompts: bool = False

    # Downstream provider
    llm_provider: Literal["mock", "groq"] = "mock"
    rag_nli_model_path: str | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-20b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    provider_timeout_seconds: float = Field(default=15.0, gt=0.5, le=120.0)

    # Request limits & retention
    max_input_chars: int = Field(default=16000, ge=128, le=200000)
    max_output_chars: int = Field(default=32000, ge=128, le=200000)
    max_documents_per_scan: int = Field(default=20, ge=1, le=100)
    max_document_chars: int = Field(default=8000, ge=128, le=100000)
    max_agent_turns: int = Field(default=5, ge=1, le=20)
    rate_limit_rpm: int = Field(default=120, ge=1, le=10000)
    allow_local_connected_endpoints: bool = False
    approval_ttl_seconds: int = Field(default=600, ge=30, le=86400)
    audit_retention_days: int = Field(default=30, ge=1, le=3650)
    allow_public_registration: bool = True
    registration_emails: str = ""
    public_registration_rpm: int = Field(default=10, ge=1, le=200)
    prometheus_token: SecretStr | None = None
    max_uploaded_eval_samples: int = Field(default=500, ge=1, le=2000)

    # Strict SMTP Email OTP Authentication & User Sessions
    smtp_host: str | None = None
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from_email: str | None = None
    smtp_use_tls: bool = True
    smtp_use_ssl: bool = False
    smtp_timeout_seconds: float = Field(default=10.0, gt=0.5, le=60.0)
    otp_ttl_seconds: int = Field(default=300, ge=60, le=1800)
    otp_max_attempts: int = Field(default=5, ge=1, le=10)
    otp_request_rpm: int = Field(default=5, ge=1, le=60)
    session_ttl_days: int = Field(default=14, ge=1, le=90)

    # CORS for local React dashboard
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    @field_validator("database_url")
    @classmethod
    def use_psycopg(cls, url: str) -> str:
        # Render supplies the generic PostgreSQL scheme. Keep escaped credentials intact.
        scheme, sep, rest = url.partition("://")
        if sep and scheme in {"postgres", "postgresql"}:
            return f"postgresql+psycopg://{rest}"
        return url

    def can_register(self, email: str) -> bool:
        if self.allow_public_registration:
            return True
        return email.strip().lower() in {
            item.strip().lower() for item in self.registration_emails.split(",") if item.strip()
        }

    @property
    def allow_legacy_workspace_registration(self) -> bool:
        return self.app_env != "production" and self.allow_public_registration


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
