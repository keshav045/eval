"""Live end-to-end pipeline trace ingestion and inspection endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.api.policies import _resolve_target_app_id
from backend.app.database.models import PipelineTrace
from backend.app.database.repositories import PipelineTraceRepository
from backend.app.database.session import get_db
from backend.app.observability.traces import (
    sanitize_trace_text,
    sanitize_trace_value,
    serialize_pipeline_trace,
)
from backend.app.schemas import (
    IdentityContext,
    PipelineTraceCompleteRequest,
    PipelineTraceCreateRequest,
    PipelineTraceResponse,
    PipelineTraceStatus,
    PipelineStepCreateRequest,
)
from backend.app.security.authentication import require_any_scope, require_scope


router = APIRouter(tags=["pipeline-traces"])


def _save_step(
    repo: PipelineTraceRepository,
    trace: PipelineTrace,
    step: PipelineStepCreateRequest,
    next_step: str | None,
) -> None:
    try:
        repo.upsert_step(
            trace=trace,
            step_id=step.step_id,
            parent_step_id=step.parent_step_id,
            stage=sanitize_trace_text(step.stage, max_len=64) or "custom",
            name=sanitize_trace_text(step.name, max_len=128) or "step",
            status=step.status,
            step_order=step.step_order,
            next_step=sanitize_trace_text(next_step, max_len=128),
            input_summary=sanitize_trace_text(step.input_summary),
            output_summary=sanitize_trace_text(step.output_summary),
            metrics=sanitize_trace_value(step.metrics),
            error_message=sanitize_trace_text(step.error_message, max_len=500),
            latency_ms=step.latency_ms,
        )
    except (ValueError, IntegrityError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "Step ID is already in use."
        raise HTTPException(status_code=409, detail={"error": "STEP_CONFLICT", "message": message}) from exc


def _get_trace_for_identity(
    repo: PipelineTraceRepository, trace_id: str, identity: IdentityContext, *, write: bool = False,
) -> PipelineTrace:
    project = None if identity.role == "admin" else identity.application_id
    if write:
        trace = repo.lock_trace(trace_id, tenant_id=identity.tenant_id, application_id=project)
        if trace is None and project is not None and repo.get_trace(trace_id, tenant_id=identity.tenant_id):
            raise HTTPException(status_code=403, detail={"error": "TRACE_FORBIDDEN", "message": "Trace belongs to another project."})
    else:
        trace = repo.get_trace(trace_id, tenant_id=identity.tenant_id)
        if trace is not None and project is not None and trace.application_id != project:
            raise HTTPException(status_code=403, detail={"error": "TRACE_FORBIDDEN", "message": "Trace belongs to another project."})
    if trace is None:
        raise HTTPException(status_code=404, detail={"error": "TRACE_NOT_FOUND", "message": "Trace not found."})
    if write and trace.source != "external":
        raise HTTPException(status_code=403, detail={"error": "TRACE_FORBIDDEN", "message": "Server-generated traces are read-only."})
    return trace


@router.post("/v1/traces", response_model=PipelineTraceResponse, status_code=status.HTTP_201_CREATED)
def create_or_start_trace(
    payload: PipelineTraceCreateRequest,
    identity: IdentityContext = Depends(require_any_scope("proxy:call", "scan:run", "traces:write")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    repo = PipelineTraceRepository(db)
    try:
        trace = repo.ensure_trace(
            tenant_id=identity.tenant_id,
            application_id=target_app,
            user_id=identity.audit_user_id or identity.user_id,
            name=sanitize_trace_text(payload.name, max_len=128) or "Pipeline Run",
            source="external",
            trace_id=payload.trace_id,
            input_summary=sanitize_trace_text(payload.input_summary),
            output_summary=sanitize_trace_text(payload.output_summary),
            metadata=sanitize_trace_value(payload.metadata),
            total_latency_ms=payload.total_latency_ms,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "TRACE_OWNERSHIP_ERROR", "message": str(exc)},
        ) from exc

    for idx, step in enumerate(payload.steps):
        next_step = step.next_step
        if next_step is None and idx + 1 < len(payload.steps):
            nxt = payload.steps[idx + 1]
            next_step = f"{nxt.stage}: {nxt.name}"
        _save_step(repo, trace, step, next_step)
    if payload.status != "RUNNING":
        repo.complete_trace(
            trace=trace,
            status=payload.status,
            output_summary=sanitize_trace_text(payload.output_summary),
            total_latency_ms=payload.total_latency_ms,
        )
    db.commit()
    return serialize_pipeline_trace(trace)


@router.post("/v1/traces/{trace_id}/steps", response_model=PipelineTraceResponse)
def add_or_update_trace_step(
    trace_id: str,
    payload: PipelineStepCreateRequest,
    identity: IdentityContext = Depends(require_any_scope("proxy:call", "scan:run", "traces:write")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    repo = PipelineTraceRepository(db)
    trace = _get_trace_for_identity(repo, trace_id, identity, write=True)
    _save_step(repo, trace, payload, payload.next_step)
    db.commit()
    return serialize_pipeline_trace(trace)


@router.post("/v1/traces/{trace_id}/complete", response_model=PipelineTraceResponse)
def complete_trace(
    trace_id: str,
    payload: PipelineTraceCompleteRequest,
    identity: IdentityContext = Depends(require_any_scope("proxy:call", "scan:run", "traces:write")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    repo = PipelineTraceRepository(db)
    trace = _get_trace_for_identity(repo, trace_id, identity, write=True)
    repo.complete_trace(
        trace=trace,
        status=payload.status,
        output_summary=sanitize_trace_text(payload.output_summary),
        metadata=sanitize_trace_value(payload.metadata),
        total_latency_ms=payload.total_latency_ms,
    )
    db.commit()
    return serialize_pipeline_trace(trace)


@router.get("/v1/traces")
def list_traces(
    application_id: str | None = Query(default=None),
    trace_status: PipelineTraceStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    include_steps: bool = Query(default=True),
    identity: IdentityContext = Depends(require_scope("events:read")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    scoped_app = application_id if identity.role == "admin" else identity.application_id
    items, total = PipelineTraceRepository(db).list_traces(
        tenant_id=identity.tenant_id,
        application_id=scoped_app,
        status=trace_status,
        limit=limit,
        offset=offset,
        include_steps=include_steps,
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [serialize_pipeline_trace(t, include_steps=include_steps) for t in items],
    }


@router.get("/v1/traces/{trace_id}", response_model=PipelineTraceResponse)
def get_trace(
    trace_id: str,
    identity: IdentityContext = Depends(require_scope("events:read")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    trace = _get_trace_for_identity(PipelineTraceRepository(db), trace_id, identity)
    return serialize_pipeline_trace(trace)
