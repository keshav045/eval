"""Role-scoped audit events, retention cleanup, and protected metrics endpoints."""

from __future__ import annotations

from datetime import datetime
from secrets import compare_digest
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import AuditRepository, ensure_utc
from backend.app.database.session import get_db
from backend.app.observability.metrics import render_prometheus_metrics
from backend.app.schemas import IdentityContext
from backend.app.security.authentication import require_admin, require_scope


router = APIRouter(tags=["events-and-metrics"])


@router.get("/v1/events")
async def list_events(
    application_id: str | None = Query(default=None),
    decision: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    category: str | None = Query(default=None),
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    identity: IdentityContext = Depends(require_scope("events:read")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    repo = AuditRepository(db)
    # Non-admins are restricted to their own application within their tenant
    scoped_app = application_id if identity.role == "admin" else identity.application_id
    items, total = repo.list_events(
        tenant_id=identity.tenant_id,
        application_id=scoped_app,
        decision=decision,
        severity=severity,
        category=category,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
        offset=offset,
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "id": ev.id,
                "request_id": ev.request_id,
                "tenant_id": ev.tenant_id,
                "application_id": ev.application_id,
                "user_id": "[redacted]" if "@" in ev.user_id else ev.user_id,
                "endpoint": ev.endpoint,
                "source_type": ev.source_type,
                "decision": ev.decision,
                "policy_version": ev.policy_version,
                "model_version": ev.model_version,
                "attack_score": ev.attack_score,
                "severity": ev.severity,
                "reason_codes": ev.reason_codes_json,
                "redacted_summary": ev.redacted_summary,
                "error_class": ev.error_class,
                "scanner_latency_ms": ev.scanner_latency_ms,
                "provider_latency_ms": ev.provider_latency_ms,
                "latency_ms": ev.latency_ms,
                "created_at": ensure_utc(ev.created_at),
                "detections": [
                    {
                        "detector": d.detector,
                        "version": d.version,
                        "category": d.category,
                        "severity": d.severity,
                        "score": d.score,
                        "redacted_details": d.redacted_details,
                    }
                    for d in ev.detections
                ],
            }
            for ev in items
        ],
    }


@router.get("/v1/events/retention")
async def get_retention(
    _identity: IdentityContext = Depends(require_admin),
    settings: Settings = Depends(get_settings),
) -> dict[str, int]:
    return {"retention_days": settings.audit_retention_days}


@router.delete("/v1/events/retention")
async def enforce_retention(
    retention_days: int | None = Query(default=None, ge=1, le=3650),
    identity: IdentityContext = Depends(require_admin),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    days = retention_days or settings.audit_retention_days
    repo = AuditRepository(db)
    deleted = repo.purge_expired_events(tenant_id=identity.tenant_id, retention_days=days)
    return {"purged_events": deleted, "retention_days": days, "tenant_id": identity.tenant_id}


@router.get("/v1/metrics")
async def get_metrics(
    application_id: str | None = Query(default=None),
    identity: IdentityContext = Depends(require_scope("metrics:read")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    repo = AuditRepository(db)
    scoped_app = application_id if identity.role == "admin" else identity.application_id
    summary = repo.get_metrics_summary(identity.tenant_id, application_id=scoped_app)
    summary["tenant_id"] = identity.tenant_id
    summary["application_id"] = scoped_app or "all_tenant_apps"
    return summary


@router.get("/v1/metrics/prometheus")
async def get_prometheus_metrics(
    authorization: str = Header(default=""),
    settings: Settings = Depends(get_settings),
) -> Response:
    token = settings.prometheus_token.get_secret_value() if settings.prometheus_token else ""
    if not token:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    scheme, _, credential = authorization.partition(" ")
    if scheme.lower() != "bearer" or not compare_digest(credential.strip().encode(), token.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, headers={"WWW-Authenticate": "Bearer"})
    payload, content_type = render_prometheus_metrics()
    return Response(content=payload, media_type=content_type)
