"""Tool authorization and human-in-the-loop approval endpoints."""

from __future__ import annotations

import time
from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import ApprovalRepository, ensure_utc
from backend.app.database.session import get_db
from backend.app.dependencies import resolve_policy_config
from backend.app.observability.activity import track_operation
from backend.app.observability.audit import record_audit_event
from backend.app.schemas import (
    ApprovalCreateRequest,
    ApprovalDecisionRequest,
    ApprovalResponse,
    DecisionAction,
    IdentityContext,
    SecurityContext,
    ToolAuthorizeRequest,
    ToolAuthorizeResponse,
)
from backend.app.security.authentication import require_scope
from backend.app.tools.approvals import ApprovalService
from backend.app.tools.authorization import ToolAuthorizer
from backend.app.tools.executor import ScopedToolExecutor


router = APIRouter(tags=["tools-and-approvals"])


def _to_approval_response(rec) -> ApprovalResponse:
    return ApprovalResponse(
        id=rec.id,
        event_id=rec.event_id,
        tenant_id=rec.tenant_id,
        application_id=rec.application_id,
        user_id=rec.user_id,
        tool=rec.tool,
        arguments_hash=rec.arguments_hash,
        arguments_preview_redacted=rec.arguments_preview_redacted,
        policy_version=rec.policy_version,
        status=rec.status,
        expiry=ensure_utc(rec.expiry),
        nonce=rec.nonce if rec.status in {"PENDING", "APPROVED"} else None,
        decided_by=rec.decided_by,
        decided_at=rec.decided_at,
        created_at=rec.created_at,
    )


@router.post("/v1/tools/authorize", response_model=ToolAuthorizeResponse)
async def authorize_tool(
    payload: ToolAuthorizeRequest,
    identity: IdentityContext = Depends(require_scope("tools:authorize")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ToolAuthorizeResponse:
    t0 = time.perf_counter()
    req_id = f"ga_tool_{uuid.uuid4().hex[:12]}"
    policy_cfg = resolve_policy_config(db, identity, payload.policy_id)
    policy_version = str(policy_cfg.get("version", "1.0.0"))

    with track_operation(
        tenant_id=identity.tenant_id,
        application_id=identity.application_id,
        operation="tool_call",
        target=payload.tool,
        stage="execute" if payload.execute else "authorize",
        request_id=req_id,
    ):
        executor = ScopedToolExecutor()
        authorizer = ToolAuthorizer()
        res_tenant, res_owner = executor._resolve_resource_ownership(payload.tool, payload.arguments)

        approval_id = payload.approval_id
        approval_nonce = payload.approval_nonce
        executed = False
        tool_output = None

        if payload.execute:
            exec_res = executor.execute(
                db=db,
                identity=identity,
                policy_config=policy_cfg,
                tool=payload.tool,
                arguments=payload.arguments,
                approval_id=payload.approval_id,
                approval_nonce=payload.approval_nonce,
            )
            decision = exec_res.decision
            authorized = exec_res.executed or decision == DecisionAction.ALLOW
            executed = exec_res.executed
            reason_codes = exec_res.reason_codes
            args_hash = exec_res.arguments_hash
            tool_output = exec_res.output
            if decision == DecisionAction.REVIEW and approval_id is None:
                svc = ApprovalService(settings)
                pending = svc.create_pending_approval(
                    db=db,
                    identity=identity,
                    policy_version=policy_version,
                    tool=payload.tool,
                    arguments=payload.arguments,
                )
                approval_id = pending.id
                approval_nonce = pending.nonce
        else:
            auth_res = authorizer.authorize(
                db=db,
                identity=identity,
                policy_config=policy_cfg,
                tool=payload.tool,
                arguments=payload.arguments,
                resource_tenant_id=res_tenant,
                resource_owner_id=res_owner,
                explicit_grants=executor.sandbox.calendar_grants,
                approval_id=payload.approval_id,
                approval_nonce=payload.approval_nonce,
            )
            decision = auth_res.decision
            authorized = auth_res.authorized
            reason_codes = auth_res.reason_codes
            args_hash = auth_res.arguments_hash
            if decision == DecisionAction.REVIEW and approval_id is None:
                svc = ApprovalService(settings)
                pending = svc.create_pending_approval(
                    db=db,
                    identity=identity,
                    policy_version=policy_version,
                    tool=payload.tool,
                    arguments=payload.arguments,
                )
                approval_id = pending.id
                approval_nonce = pending.nonce

    total_ms = (time.perf_counter() - t0) * 1000
    ctx = SecurityContext(
        request_id=req_id,
        identity=identity,
        tenant_id=identity.tenant_id,
        app_id=identity.application_id,
        source_type="tool_call",
    )
    record_audit_event(
        db=db,
        ctx=ctx,
        endpoint="/v1/tools/authorize",
        decision=decision.value,
        policy_version=policy_version,
        model_version=None,
        attack_score=1.0 if decision == DecisionAction.BLOCK else 0.0,
        reason_codes=[*reason_codes, f"TOOL:{payload.tool}"],
        findings=[],
        scanner_latency_ms=total_ms,
        provider_latency_ms=0.0,
        latency_ms=total_ms,
    )

    return ToolAuthorizeResponse(
        request_id=req_id,
        decision=decision,
        authorized=authorized,
        executed=executed,
        reason_codes=reason_codes,
        approval_id=approval_id,
        approval_nonce=approval_nonce,
        arguments_hash=args_hash,
        policy_version=policy_version,
        tool_output=tool_output,
        latency_ms=round(total_ms, 2),
    )


@router.post("/v1/approvals", response_model=ApprovalResponse, status_code=status.HTTP_201_CREATED)
async def create_approval(
    payload: ApprovalCreateRequest,
    identity: IdentityContext = Depends(require_scope("approvals:create")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ApprovalResponse:
    policy_cfg = resolve_policy_config(db, identity, payload.policy_id)
    policy_version = str(policy_cfg.get("version", "1.0.0"))
    svc = ApprovalService(settings)
    approval = svc.create_pending_approval(
        db=db,
        identity=identity,
        policy_version=policy_version,
        tool=payload.tool,
        arguments=payload.arguments,
        event_id=payload.event_id,
        idempotency_key=payload.idempotency_key,
    )
    return _to_approval_response(approval)


@router.get("/v1/approvals", response_model=list[ApprovalResponse])
async def list_approvals(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    identity: IdentityContext = Depends(require_scope("approvals:decide")),
    db: Session = Depends(get_db),
) -> list[ApprovalResponse]:
    repo = ApprovalRepository(db)
    records = repo.list_for_tenant(identity.tenant_id, status=status_filter, limit=limit)
    return [_to_approval_response(r) for r in records]


@router.post("/v1/approvals/{approval_id}/decision", response_model=ApprovalResponse)
async def decide_approval(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    identity: IdentityContext = Depends(require_scope("approvals:decide")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ApprovalResponse:
    svc = ApprovalService(settings)
    updated = svc.decide_approval(
        db=db,
        identity=identity,
        approval_id=approval_id,
        decision=payload.decision,
        reason=payload.reason,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "APPROVAL_NOT_FOUND", "message": "Approval record not found for tenant."},
        )
    ctx = SecurityContext(
        request_id=f"ga_apr_{uuid.uuid4().hex[:12]}",
        identity=identity,
        tenant_id=updated.tenant_id,
        app_id=updated.application_id,
        source_type="tool_approval",
    )
    record_audit_event(
        db=db,
        ctx=ctx,
        endpoint="/v1/approvals/decision",
        decision=DecisionAction.ALLOW.value if updated.status == "APPROVED" else DecisionAction.BLOCK.value,
        policy_version=updated.policy_version,
        model_version=None,
        attack_score=0.0,
        reason_codes=[f"TOOL:{updated.tool}", f"APPROVAL_{updated.status}"],
        findings=[],
        scanner_latency_ms=0.0,
        provider_latency_ms=0.0,
        latency_ms=0.0,
    )
    return _to_approval_response(updated)
