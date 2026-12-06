"""Structured, redacted audit logging and database persistence."""

from __future__ import annotations

import json
import logging
from typing import Iterable

from sqlalchemy.orm import Session

from backend.app.database.repositories import AuditRepository
from backend.app.observability.metrics import DETECTION_COUNTER, record_request_metrics
from backend.app.schemas import Finding, SecurityContext


logger = logging.getLogger("guardai.audit")


def _highest_severity(findings: Iterable[Finding]) -> str:
    order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    best = "low"
    for f in findings:
        if order.get(f.severity.value, 0) > order.get(best, 0):
            best = f.severity.value
    return best


def build_redacted_summary(findings: list[Finding], reason_codes: list[str]) -> str:
    """Summarize event without ever storing raw user prompts, PII, or secrets."""
    if not findings and not reason_codes:
        return "clean"
    cats = sorted({f.category for f in findings})
    codes = ",".join(reason_codes[:6]) if reason_codes else "none"
    return f"categories={','.join(cats) or 'none'} reasons={codes} findings={len(findings)}"


def record_audit_event(
    *,
    db: Session,
    ctx: SecurityContext,
    endpoint: str,
    decision: str,
    policy_version: str,
    model_version: str | None,
    attack_score: float,
    reason_codes: list[str],
    findings: list[Finding],
    scanner_latency_ms: float,
    provider_latency_ms: float,
    latency_ms: float,
    provider_name: str | None = None,
    error_class: str | None = None,
):
    severity = _highest_severity(findings)
    summary = build_redacted_summary(findings, reason_codes)
    user_id = ctx.identity.audit_user_id or ctx.identity.user_id
    if "@" in user_id:
        user_id = "[redacted]"

    detection_rows = []
    for f in findings:
        DETECTION_COUNTER.labels(
            detector=f.detector, category=f.category, severity=f.severity.value
        ).inc()
        detection_rows.append(
            {
                "detector": f.detector,
                "version": f.detector_version,
                "category": f.category,
                "severity": f.severity.value,
                "score": round(float(f.score), 4),
                # Never write raw span values into redacted_details
                "redacted_details": f.reason,
            }
        )

    repo = AuditRepository(db)
    event_obj = repo.record_event(
        request_id=ctx.request_id,
        tenant_id=ctx.tenant_id,
        application_id=ctx.app_id,
        user_id=user_id,
        endpoint=endpoint,
        source_type=ctx.source_type,
        decision=decision,
        policy_version=policy_version,
        model_version=model_version,
        attack_score=round(float(attack_score), 4),
        severity=severity,
        reason_codes=reason_codes,
        redacted_summary=summary,
        error_class=error_class,
        scanner_latency_ms=round(scanner_latency_ms, 2),
        provider_latency_ms=round(provider_latency_ms, 2),
        latency_ms=round(latency_ms, 2),
        detections=detection_rows,
    )

    record_request_metrics(
        endpoint=endpoint,
        decision=decision,
        policy_version=policy_version,
        scanner_ms=scanner_latency_ms,
        e2e_ms=latency_ms,
        provider=provider_name,
        provider_ms=provider_latency_ms,
        error_class=error_class,
    )

    logger.info(
        json.dumps(
            {
                "correlation_id": ctx.request_id,
                "tenant_id": ctx.tenant_id,
                "app_id": ctx.app_id,
                "endpoint": endpoint,
                "decision": decision,
                "policy_version": policy_version,
                "model_version": model_version,
                "scanner_latency_ms": round(scanner_latency_ms, 2),
                "provider_latency_ms": round(provider_latency_ms, 2),
                "latency_ms": round(latency_ms, 2),
                "error_class": error_class,
            }
        )
    )
    return event_obj
