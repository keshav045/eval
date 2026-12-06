"""Pytest fixtures providing isolated per-test SQLite state and TestClient."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

# Force test environment before importing app modules
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("PROMPT_CLASSIFIER_BACKEND", "heuristic")
os.environ.setdefault("LLM_PROVIDER", "mock")

from backend.app.api.auth import otp_request_limiter, otp_verify_limiter
from backend.app.config import get_settings
from backend.app.database.seed import DEV_SYNTHETIC_KEYS, seed_development_data
from backend.app.database.session import get_session_factory, init_db, reset_engine
from backend.app.main import create_app
from backend.app.security.authentication import rate_limiter
from backend.app.security.classifier_runtime import reset_classifier_runtime
from backend.app.tools.executor import reset_default_sandbox


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_guardai.db"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("PROMPT_CLASSIFIER_BACKEND", "heuristic")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("RATE_LIMIT_RPM", "120")

    get_settings.cache_clear()
    reset_classifier_runtime()
    reset_default_sandbox()
    rate_limiter.reset()
    otp_request_limiter.reset()
    otp_verify_limiter.reset()

    reset_engine(f"sqlite:///{db_file.as_posix()}")
    init_db()
    with get_session_factory()() as db:
        seed_development_data(db)

    app = create_app()
    with TestClient(app) as client:
        yield client

    get_settings.cache_clear()
    reset_classifier_runtime()


@pytest.fixture()
def alpha_admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {DEV_SYNTHETIC_KEYS['alpha_admin']['raw']}"}


@pytest.fixture()
def alpha_caller_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {DEV_SYNTHETIC_KEYS['alpha_caller']['raw']}"}


@pytest.fixture()
def beta_admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {DEV_SYNTHETIC_KEYS['beta_admin']['raw']}"}
