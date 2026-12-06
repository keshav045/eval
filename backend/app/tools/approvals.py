"""Approval lifecycle management for human-in-the-loop tool execution."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.models import Approval
from backend.app.database.repositories import ApprovalRepository
from backend.app.schemas import IdentityContext
from backend.app.tools.registry import canonical_arguments_hash, redacted_arguments_preview


class ApprovalService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def create_pending_approval(
        self,
        *,
        db: Session,
        identity: IdentityContext,
        policy_version: str,
        tool: str,
        arguments: dict,
        event_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> Approval:
        repo = ApprovalRepository(db)
        return repo.create_pending(
            tenant_id=identity.tenant_id,
            application_id=identity.application_id,
            user_id=identity.user_id,
            tool=tool,
            arguments_hash=canonical_arguments_hash(tool, arguments),
            arguments_preview_redacted=redacted_arguments_preview(tool, arguments),
            policy_version=policy_version,
            ttl_seconds=self.settings.approval_ttl_seconds,
            event_id=event_id,
            idempotency_key=idempotency_key,
        )

    def decide_approval(
        self,
        *,
        db: Session,
        identity: IdentityContext,
        approval_id: str,
        decision: str,
        reason: str | None = None,
    ) -> Approval | None:
        repo = ApprovalRepository(db)
        return repo.decide(
            approval_id=approval_id,
            tenant_id=identity.tenant_id,
            decided_by=identity.user_id,
            decision=decision,
            reason=reason,
        )
