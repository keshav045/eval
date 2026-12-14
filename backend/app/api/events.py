"""Role-scoped audit events, retention cleanup, and protected metrics endpoints."""

from __future__ import annotations

from datetime import datetime
from secrets import compare_digest
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database.repositories import (
    ApprovalRepository,
    AuditRepository,
    EvaluationRepository,
    PipelineTraceRepository,
    ensure_utc,
)
from backend.app.database.session import get_db
from backend.app.observability.activity import extract_tool_names, get_activity_tracker
from backend.app.observability.metrics import render_prometheus_metrics
from backend.app.observability.traces import serialize_pipeline_trace
from backend.app.schemas import IdentityContext
from backend.app.security.authentication import require_admin, require_scope


router = APIRouter(tags=["events-and-metrics"])


def _serialize_event(ev) -> dict[str, Any]:
    reasons = list(ev.reason_codes_json or [])
    return {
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
        "reason_codes": reasons,
        "tools_called": extract_tool_names(reasons),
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
        "items": [_serialize_event(ev) for ev in items],
    }


@router.get("/v1/events/live")
@router.get("/v1/activity")
async def get_live_activity(
    application_id: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    identity: IdentityContext = Depends(require_scope("events:read")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return currently ongoing operations, pending tool approvals, and recent redacted audit events."""
    scoped_app = application_id if identity.role == "admin" else identity.application_id
    ongoing = get_activity_tracker().list_active(identity.tenant_id, application_id=scoped_app)
    seen_req_ids = {item.get("request_id") for item in ongoing if item.get("request_id")}

    eval_runs = EvaluationRepository(db).list_runs(identity.tenant_id, application_id=scoped_app, limit=20)
    for run in eval_runs:
        if run.status in {"QUEUED", "RUNNING"} and run.id not in seen_req_ids:
            ongoing.append(
                {
                    "op_id": run.id,
                    "tenant_id": identity.tenant_id,
                    "application_id": run.application_id,
                    "operation": "evaluation",
                    "target": run.dataset_version,
                    "stage": run.status.lower(),
                    "request_id": run.id,
                    "tools_called": [],
                    "elapsed_ms": None,
                    "started_at": ensure_utc(run.created_at),
                }
            )

    trace_repo = PipelineTraceRepository(db)
    trace_rows, total_traces = trace_repo.list_traces(
        tenant_id=identity.tenant_id,
        application_id=scoped_app,
        limit=min(limit, 20),
        offset=0,
    )
    running, running_total = trace_repo.list_traces(
        tenant_id=identity.tenant_id, application_id=scoped_app, status="RUNNING", limit=min(limit, 20),
    )
    for trace in running:
        if trace.id not in seen_req_ids:
            last_step = trace.steps[-1] if trace.steps else None
            ongoing.append(
                {
                    "op_id": trace.id,
                    "tenant_id": identity.tenant_id,
                    "application_id": trace.application_id,
                    "operation": "pipeline",
                    "target": trace.name,
                    "stage": f"{last_step.stage}: {last_step.name}" if last_step else "started",
                    "request_id": trace.id,
                    "tools_called": [s.name for s in trace.steps if s.stage == "tool_call"],
                    "elapsed_ms": None,
                    "started_at": ensure_utc(trace.started_at),
                }
            )
    recent_traces = [serialize_pipeline_trace(t) for t in trace_rows]

    approvals = ApprovalRepository(db).list_for_tenant(identity.tenant_id, status="PENDING", limit=50)
    if scoped_app:
        approvals = [a for a in approvals if a.application_id == scoped_app]
    pending_approvals = [
        {
            "id": a.id,
            "application_id": a.application_id,
            "tool": a.tool,
            "arguments_preview_redacted": a.arguments_preview_redacted,
            "user_id": "[redacted]" if "@" in a.user_id else a.user_id,
            "policy_version": a.policy_version,
            "status": a.status,
            "created_at": ensure_utc(a.created_at),
            "expiry": ensure_utc(a.expiry),
        }
        for a in approvals
    ]

    recent_rows, total = AuditRepository(db).list_events(
        tenant_id=identity.tenant_id,
        application_id=scoped_app,
        limit=limit,
        offset=0,
    )
    recent_events = [_serialize_event(ev) for ev in recent_rows]
    tool_calls_count = sum(1 for ev in recent_events if ev["tools_called"] or ev["endpoint"] == "/v1/tools/authorize")
    blocked_count = sum(1 for ev in recent_events if ev["decision"] in {"BLOCK", "REVIEW"})

    return {
        "ongoing": ongoing,
        "pending_approvals": pending_approvals,
        "recent_events": recent_events,
        "recent_traces": recent_traces,
        "summary": {
            "ongoing_count": len(ongoing),
            "pending_approval_count": len(pending_approvals),
            "recent_events_count": len(recent_events),
            "total_events": total,
            "tool_calls_count": tool_calls_count,
            "blocked_or_review_count": blocked_count,
            "total_traces": total_traces,
            "running_traces_count": running_total,
        },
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
