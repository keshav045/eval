"""FastAPI dependency providers for GuardAI services, policies, and providers."""

from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import PolicyRepository
from backend.app.database.seed import load_default_policy_config
from backend.app.providers.base import BaseLLMProvider
from backend.app.providers.groq_provider import GroqLLMProvider
from backend.app.providers.mock_provider import MockLLMProvider
from backend.app.schemas import IdentityContext


def resolve_policy_config(
    db: Session, identity: IdentityContext, policy_id: str | None = None
) -> dict:
    """Resolve active policy strictly scoped to the caller's authenticated application."""
    repo = PolicyRepository(db)
    record = repo.get_active_policy(identity.application_id, policy_id)
    if record is not None:
        return dict(record.config_json)
    if policy_id and policy_id != "default":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "POLICY_NOT_FOUND", "message": "Active policy not found in this project."},
        )
    return load_default_policy_config()


def get_llm_provider(settings: Settings | None = None) -> BaseLLMProvider:
    cfg = settings or get_settings()
    if cfg.llm_provider == "groq":
        return GroqLLMProvider(cfg)
    return MockLLMProvider()
