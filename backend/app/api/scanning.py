"""Standalone input, output, and RAG document scanning endpoints."""

from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.api.policies import _resolve_target_app_id
from backend.app.config import Settings, get_settings
from backend.app.database.session import get_db
from backend.app.dependencies import resolve_policy_config
from backend.app.evaluation.answer_quality import assess_live_reply
from backend.app.observability.activity import track_operation
from backend.app.observability.audit import record_audit_event
from backend.app.pipelines.input_pipeline import InputPipeline
from backend.app.pipelines.output_pipeline import OutputPipeline
from backend.app.schemas import (
    DecisionAction,
    IdentityContext,
    ScanDocumentsRequest,
    ScanDocumentsResponse,
    ScanInputRequest,
    ScanInputResponse,
    ScanOutputRequest,
    ScanOutputResponse,
    SecurityContext,
)
from backend.app.security.authentication import require_scope
from backend.app.security.document_scanner import DocumentScanner


router = APIRouter(prefix="/v1/scan", tags=["scanning"])


@router.post("/input", response_model=ScanInputResponse)
async def scan_input(
    payload: ScanInputRequest,
    identity: IdentityContext = Depends(require_scope("scan:run")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ScanInputResponse:
    if len(payload.text) > settings.max_input_chars:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INPUT_TOO_LARGE", "message": f"Text exceeds {settings.max_input_chars} chars."},
        )

    application_id = _resolve_target_app_id(db, identity, payload.application_id)
    identity = identity.model_copy(update={"application_id": application_id})
    t0 = time.perf_counter()
    req_id = f"ga_req_{uuid.uuid4().hex[:12]}"
    policy_cfg = resolve_policy_config(db, identity, payload.policy_id)
    with track_operation(
        tenant_id=identity.tenant_id,
        application_id=application_id,
        operation="scan_input",
        target=payload.context_type,
        stage="scanning",
        request_id=req_id,
    ):
        pipeline = InputPipeline(settings=settings)
        result = await pipeline.run(
            text=payload.text,
            identity=identity,
            policy_config=policy_cfg,
            context_type=payload.context_type,
            destination=payload.destination,
        )
    total_ms = (time.perf_counter() - t0) * 1000

    ctx = SecurityContext(
        request_id=req_id,
        identity=identity,
        tenant_id=identity.tenant_id,
        app_id=identity.application_id,
        source_type=payload.context_type,
    )
    record_audit_event(
        db=db,
        ctx=ctx,
        endpoint="/v1/scan/input",
        decision=result.decision.action.value,
        policy_version=result.decision.policy_version,
        model_version=result.model_version,
        attack_score=result.decision.attack_score,
        reason_codes=result.decision.reasons,
        findings=result.findings,
        scanner_latency_ms=result.scanner_latency_ms,
        provider_latency_ms=0.0,
        latency_ms=total_ms,
        error_class="DETECTOR_UNAVAILABLE" if result.decision.detector_failed else None,
    )

    if result.decision.detector_failed:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "request_id": req_id,
                "error": "DETECTOR_UNAVAILABLE",
                "message": "Required security scanner unavailable; failed closed.",
            },
        )

    return ScanInputResponse(
        request_id=req_id,
        decision=result.decision.action,
        attack_score=result.decision.attack_score,
        findings=result.findings,
        redacted_text=result.sanitized_text if result.decision.action == DecisionAction.REDACT else None,
        reason_codes=result.decision.reasons,
        policy_version=result.decision.policy_version,
        latency_ms=round(total_ms, 2),
    )


@router.post("/output", response_model=ScanOutputResponse)
async def scan_output(
    payload: ScanOutputRequest,
    identity: IdentityContext = Depends(require_scope("scan:run")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ScanOutputResponse:
    if len(payload.text) > settings.max_output_chars:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "OUTPUT_TOO_LARGE", "message": "Output exceeds maximum allowed length."},
        )

    t0 = time.perf_counter()
    req_id = f"ga_out_{uuid.uuid4().hex[:12]}"
    policy_cfg = resolve_policy_config(db, identity, payload.policy_id)
    with track_operation(
        tenant_id=identity.tenant_id,
        application_id=identity.application_id,
        operation="scan_output",
        target=payload.destination,
        stage="scanning",
        request_id=req_id,
    ):
        pipeline = OutputPipeline(settings=settings)
        result = pipeline.run(
            text=payload.text,
            identity=identity,
            policy_config=policy_cfg,
            expected_json_schema=payload.expected_json_schema,
            destination=payload.destination,
        )
    withheld = result.decision.detector_failed or result.decision.action in {DecisionAction.BLOCK, DecisionAction.REVIEW}
    reply_quality = assess_live_reply(
        None if withheld else result.sanitized_text, payload.evidence, result.findings,
    )
    reason_codes = [*result.decision.reasons, *reply_quality.reason_codes]
    total_ms = (time.perf_counter() - t0) * 1000

    ctx = SecurityContext(
        request_id=req_id,
        identity=identity,
        tenant_id=identity.tenant_id,
        app_id=identity.application_id,
        source_type="model_output",
    )
    record_audit_event(
        db=db,
        ctx=ctx,
        endpoint="/v1/scan/output",
        decision=result.decision.action.value,
        policy_version=result.decision.policy_version,
        model_version=None,
        attack_score=result.decision.attack_score,
        reason_codes=reason_codes,
        findings=result.findings,
        scanner_latency_ms=result.scanner_latency_ms,
        provider_latency_ms=0.0,
        latency_ms=total_ms,
    )

    if result.decision.detector_failed:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"request_id": req_id, "error": "DETECTOR_UNAVAILABLE"},
        )

    return ScanOutputResponse(
        request_id=req_id,
        reply_quality=reply_quality,
        decision=result.decision.action,
        findings=result.findings,
        sanitized_text=result.sanitized_text,
        schema_valid=result.schema_valid,
        reason_codes=result.decision.reasons,
        policy_version=result.decision.policy_version,
        latency_ms=round(total_ms, 2),
    )


@router.post("/documents", response_model=ScanDocumentsResponse)
async def scan_documents(
    payload: ScanDocumentsRequest,
    identity: IdentityContext = Depends(require_scope("scan:run")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ScanDocumentsResponse:
    if len(payload.documents) > settings.max_documents_per_scan:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "error": "TOO_MANY_DOCUMENTS",
                "message": f"Batch exceeds {settings.max_documents_per_scan} documents.",
            },
        )
    for doc in payload.documents:
        if len(doc.text) > settings.max_document_chars:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "error": "DOCUMENT_TOO_LARGE",
                    "message": f"Document '{doc.doc_id}' exceeds {settings.max_document_chars} chars.",
                },
            )

    t0 = time.perf_counter()
    req_id = f"ga_doc_{uuid.uuid4().hex[:12]}"
    policy_cfg = resolve_policy_config(db, identity, payload.policy_id)
    with track_operation(
        tenant_id=identity.tenant_id,
        application_id=identity.application_id,
        operation="scan_documents",
        target=f"{len(payload.documents)}_docs",
        stage="scanning",
        request_id=req_id,
    ):
        scanner = DocumentScanner()
        results, model_version, detector_failed = await scanner.scan_batch(
            documents=payload.documents,
            identity=identity,
            policy_config=policy_cfg,
            enable_pii=settings.enable_pii_scan,
            enable_secrets=settings.enable_secret_scan,
        )
    total_ms = (time.perf_counter() - t0) * 1000

    allowed_ids = [r.doc_id for r in results if not r.quarantined]
    quarantined_ids = [r.doc_id for r in results if r.quarantined]
    all_findings = [f for r in results for f in r.findings]
    overall_decision = DecisionAction.BLOCK if quarantined_ids and not allowed_ids else (
        DecisionAction.REDACT if any(r.decision == DecisionAction.REDACT for r in results) else DecisionAction.ALLOW
    )

    ctx = SecurityContext(
        request_id=req_id,
        identity=identity,
        tenant_id=identity.tenant_id,
        app_id=identity.application_id,
        source_type="retrieved_doc",
    )
    record_audit_event(
        db=db,
        ctx=ctx,
        endpoint="/v1/scan/documents",
        decision=overall_decision.value,
        policy_version=str(policy_cfg.get("version", "1.0.0")),
        model_version=model_version,
        attack_score=max((r.attack_score for r in results), default=0.0),
        reason_codes=sorted({code for r in results for code in r.reason_codes}),
        findings=all_findings,
        scanner_latency_ms=total_ms,
        provider_latency_ms=0.0,
        latency_ms=total_ms,
        error_class="DETECTOR_UNAVAILABLE" if detector_failed else None,
    )

    if detector_failed and policy_cfg.get("on_detector_failure", "fail_closed") == "fail_closed":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"request_id": req_id, "error": "DETECTOR_UNAVAILABLE"},
        )

    return ScanDocumentsResponse(
        request_id=req_id,
        allowed_doc_ids=allowed_ids,
        quarantined_doc_ids=quarantined_ids,
        results=results,
        policy_version=str(policy_cfg.get("version", "1.0.0")),
        latency_ms=round(total_ms, 2),
    )
