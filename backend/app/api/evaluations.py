"""Evaluation run trigger and results retrieval endpoints."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.api.policies import _resolve_target_app_id
from backend.app.config import get_settings
from backend.app.database.models import PipelineTrace, new_id
from backend.app.database.repositories import EvaluationRepository, PipelineTraceRepository
from backend.app.database.session import get_db, get_session_factory
from backend.app.dependencies import resolve_policy_config
from backend.app.observability.activity import track_operation
from backend.app.evaluation.answer_quality import CHECK_VERSION, execute_answer_run, parse_answer_cases
from backend.app.evaluation.benchmark_runner import execute_evaluation_run
from backend.app.evaluation.chatbot_endpoint import MAX_CONNECTED_CASES, validate_chatbot_endpoint
from backend.app.evaluation.dataset_loader import EvaluationExample, parse_jsonl_examples
from backend.app.evaluation.overall_eval import (
    OVERALL_EVAL_VERSION,
    execute_overall_run,
    get_connected_starter_jsonl,
    get_starter_overall_jsonl,
    parse_overall_cases,
    validate_connected_cases,
)
from backend.app.evaluation.rag_pipeline_eval import (
    execute_rag_pipeline_run,
    parse_rag_inputs,
)
from backend.app.evaluation.research_report_eval import (
    REPORT_AUDIT_VERSION,
    STARTER_RESEARCH_REPORT_JSON,
)
from backend.app.evaluation.scoring.reliability_runner import execute_reliability_run
from backend.app.schemas import (
    AnswerEvaluationRequest,
    EvaluationRunRequest,
    EvaluationUploadRequest,
    IdentityContext,
    OverallEvaluationRequest,
    ReliabilityEvaluationRequest,
    ResearchReportAuditRequest,
)
from backend.app.security.authentication import SlidingWindowRateLimiter, check_rate_limit, require_scope


router = APIRouter(prefix="/v1/evaluations", tags=["evaluations"])
_eval_execution_lock = threading.Lock()
_connected_slots = threading.BoundedSemaphore(4)
_connected_rate_limiter = SlidingWindowRateLimiter()


def _execute_evaluation_run_serialized(**kwargs: Any) -> None:
    ident = kwargs.get("identity")
    cfg = kwargs.get("request_cfg")
    with track_operation(
        tenant_id=ident.tenant_id if ident else "unknown",
        application_id=ident.application_id if ident else "unknown",
        operation="evaluation",
        target=f"benchmark:{getattr(cfg, 'dataset_split', 'custom')}",
        stage="running",
        request_id=kwargs.get("run_id"),
    ):
        with _eval_execution_lock:
            execute_evaluation_run(**kwargs)


def _execute_overall_run_serialized(**kwargs: Any) -> None:
    ident = kwargs.get("identity")
    with track_operation(
        tenant_id=ident.tenant_id if ident else "unknown",
        application_id=ident.application_id if ident else "unknown",
        operation="evaluation",
        target=f"overall:{kwargs.get('mode', 'captured')}",
        stage="running",
        request_id=kwargs.get("run_id"),
    ):
        with _eval_execution_lock:
            execute_overall_run(**kwargs)


def _execute_connected_run(**kwargs: Any) -> None:
    ident = kwargs.get("identity")
    try:
        with track_operation(
            tenant_id=ident.tenant_id if ident else "unknown",
            application_id=ident.application_id if ident else "unknown",
            operation="evaluation",
            target="overall:connected",
            stage="calling_connected_chatbot",
            request_id=kwargs.get("run_id"),
        ):
            execute_overall_run(**kwargs)
    finally:
        _connected_slots.release()


def _execute_rag_pipeline_serialized(**kwargs: Any) -> None:
    tenant_id = kwargs.pop("activity_tenant_id", "unknown")
    app_id = kwargs.pop("activity_application_id", "unknown")
    with track_operation(
        tenant_id=tenant_id,
        application_id=app_id,
        operation="evaluation",
        target="rag_audit",
        stage="evaluating",
        request_id=kwargs.get("run_id"),
    ):
        with _eval_execution_lock:
            execute_rag_pipeline_run(**kwargs)


def _execute_reliability_serialized(**kwargs: Any) -> None:
    tenant_id = kwargs.pop("activity_tenant_id", "unknown")
    app_id = kwargs.pop("activity_application_id", "unknown")
    with track_operation(
        tenant_id=tenant_id,
        application_id=app_id,
        operation="evaluation",
        target=f"reliability:{kwargs.get('split', 'validation')}",
        stage="evaluating",
        request_id=kwargs.get("run_id"),
    ):
        with _eval_execution_lock:
            execute_reliability_run(**kwargs)


def _queue_evaluation_run(
    *,
    db: Session,
    background_tasks: BackgroundTasks,
    identity: IdentityContext,
    target_app_id: str,
    policy_id: str | None,
    dataset_version: str,
    request_cfg: EvaluationRunRequest | EvaluationUploadRequest,
    stored_config: dict[str, Any],
    examples_override: list[EvaluationExample] | None = None,
    dataset_hash_override: str | None = None,
) -> dict[str, Any]:
    target_identity = identity.model_copy(update={"application_id": target_app_id})
    policy_cfg = resolve_policy_config(db, target_identity, policy_id)
    policy_version = str(policy_cfg.get("version", "1.0.0"))
    repo = EvaluationRepository(db)
    run = repo.create_run(
        application_id=target_app_id,
        dataset_version=dataset_version,
        model_version=",".join(request_cfg.configurations),
        policy_version=policy_version,
        config=stored_config,
    )

    background_tasks.add_task(
        _execute_evaluation_run_serialized,
        run_id=run.id,
        session_factory=get_session_factory(),
        identity=target_identity,
        policy_config=policy_cfg,
        request_cfg=request_cfg,
        datasets_dir=Path(__file__).resolve().parents[3] / "datasets",
        examples_override=examples_override,
        dataset_hash_override=dataset_hash_override,
    )
    return {
        "run_id": run.id,
        "application_id": run.application_id,
        "status": run.status,
        "dataset_version": run.dataset_version,
        "policy_version": run.policy_version,
    }


def _queue_rag_pipeline_run(
    *,
    db: Session,
    background_tasks: BackgroundTasks,
    identity: IdentityContext,
    payload: ResearchReportAuditRequest,
    dataset_prefix: str = "report",
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    try:
        normalized_report, report_hash, normalized_trace = parse_rag_inputs(
            payload.report_json, payload.langsmith_trace
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INVALID_RESEARCH_REPORT", "message": str(exc)},
        ) from exc

    run = EvaluationRepository(db).create_run(
        application_id=target_app,
        dataset_version=f"{dataset_prefix}:{payload.dataset_name}",
        model_version=REPORT_AUDIT_VERSION,
        policy_version="none",
        config={
            "dataset_name": payload.dataset_name,
            "report_hash": report_hash,
            "trace_present": normalized_trace is not None,
            "required_dimensions": payload.required_dimensions,
        },
    )
    background_tasks.add_task(
        _execute_rag_pipeline_serialized,
        run_id=run.id,
        session_factory=get_session_factory(),
        report=normalized_report,
        report_hash=report_hash,
        trace=normalized_trace,
        semantic_judge=payload.semantic_judge,
        expected_question=payload.expected_question,
        required_dimensions=payload.required_dimensions,
        reference_answer=payload.reference_answer,
        expected_topics=payload.expected_topics,
        activity_tenant_id=identity.tenant_id,
        activity_application_id=target_app,
    )
    return {
        "run_id": run.id,
        "application_id": run.application_id,
        "status": run.status,
        "dataset_version": run.dataset_version,
        "policy_version": run.policy_version,
    }


@router.get("/report-audit/starter")
@router.get("/rag/starter")
async def get_report_audit_starter(
    _identity: IdentityContext = Depends(require_scope("evaluations:run")),
) -> dict[str, Any]:
    return {"report_json": STARTER_RESEARCH_REPORT_JSON}


@router.post("/report-audit", status_code=status.HTTP_202_ACCEPTED)
async def audit_research_report(
    payload: ResearchReportAuditRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _queue_rag_pipeline_run(
        db=db, background_tasks=background_tasks, identity=identity, payload=payload, dataset_prefix="report"
    )


@router.post("/rag", status_code=status.HTTP_202_ACCEPTED)
async def evaluate_rag_pipeline_endpoint(
    payload: ResearchReportAuditRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _queue_rag_pipeline_run(
        db=db, background_tasks=background_tasks, identity=identity, payload=payload, dataset_prefix="rag"
    )


@router.post("/reliability", status_code=status.HTTP_202_ACCEPTED)
async def evaluate_golden_reliability(
    payload: ReliabilityEvaluationRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    run = EvaluationRepository(db).create_run(
        application_id=target_app,
        dataset_version=f"reliability:{payload.dataset_name}",
        model_version=REPORT_AUDIT_VERSION,
        policy_version="none",
        config={"dataset_name": payload.dataset_name, "split": payload.split},
    )
    background_tasks.add_task(
        _execute_reliability_serialized,
        run_id=run.id,
        session_factory=get_session_factory(),
        split=payload.split,
        custom_cases=payload.custom_cases,
        activity_tenant_id=identity.tenant_id,
        activity_application_id=target_app,
    )
    return {
        "run_id": run.id,
        "application_id": run.application_id,
        "status": run.status,
        "dataset_version": run.dataset_version,
        "policy_version": run.policy_version,
    }


@router.post("/run", status_code=status.HTTP_202_ACCEPTED)
async def launch_evaluation(
    payload: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    return _queue_evaluation_run(
        db=db,
        background_tasks=background_tasks,
        identity=identity,
        target_app_id=target_app,
        policy_id=payload.policy_id,
        dataset_version=f"guardai-v1:{payload.dataset_split}",
        request_cfg=payload,
        stored_config=payload.model_dump(),
    )


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_and_launch_evaluation(
    payload: EvaluationUploadRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    settings = get_settings()
    try:
        examples, dataset_hash = parse_jsonl_examples(
            payload.jsonl_content, max_samples=settings.max_uploaded_eval_samples
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INVALID_DATASET", "message": str(exc)},
        ) from exc

    stored_config = {
        "dataset_name": payload.dataset_name,
        "sample_count": len(examples),
        "dataset_hash": dataset_hash,
        "application_id": target_app,
        "policy_id": payload.policy_id,
        "configurations": list(payload.configurations),
        "seed": payload.seed,
    }
    return _queue_evaluation_run(
        db=db,
        background_tasks=background_tasks,
        identity=identity,
        target_app_id=target_app,
        policy_id=payload.policy_id,
        dataset_version=f"custom:{payload.dataset_name}",
        request_cfg=payload,
        stored_config=stored_config,
        examples_override=examples,
        dataset_hash_override=dataset_hash,
    )


@router.post("/answers", status_code=status.HTTP_202_ACCEPTED)
def launch_answer_evaluation(
    payload: AnswerEvaluationRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    try:
        cases, dataset_hash = parse_answer_cases(payload.jsonl_content, get_settings().max_uploaded_eval_samples)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INVALID_ANSWER_DATASET", "message": str(exc)},
        ) from exc

    run = EvaluationRepository(db).create_run(
        application_id=target_app,
        dataset_version=f"answers:{payload.dataset_name}",
        model_version=CHECK_VERSION,
        policy_version="none",
        config={"dataset_name": payload.dataset_name, "sample_count": len(cases), "dataset_hash": dataset_hash},
    )
    background_tasks.add_task(
        execute_answer_run, run_id=run.id, session_factory=get_session_factory(), cases=cases, dataset_hash=dataset_hash,
    )
    return {
        "run_id": run.id, "application_id": run.application_id, "status": run.status,
        "dataset_version": run.dataset_version, "policy_version": run.policy_version,
    }


@router.get("/overall/starter")
async def get_overall_starter_dataset(
    connected: bool = False,
    _identity: IdentityContext = Depends(require_scope("evaluations:run")),
) -> dict[str, Any]:
    return {"jsonl_content": get_connected_starter_jsonl() if connected else get_starter_overall_jsonl()}


@router.post("/overall", status_code=status.HTTP_202_ACCEPTED)
async def evaluate_overall_model(
    payload: OverallEvaluationRequest,
    background_tasks: BackgroundTasks,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    target_app = _resolve_target_app_id(db, identity, payload.application_id)
    target_identity = identity.model_copy(update={"application_id": target_app})
    policy_cfg = resolve_policy_config(db, target_identity, payload.policy_id)
    policy_version = str(policy_cfg.get("version", "1.0.0"))
    settings = get_settings()
    connected = payload.mode == "connected"
    mode_limit = {"connected": MAX_CONNECTED_CASES, "live_model": 100}.get(payload.mode)
    max_cases = min(settings.max_uploaded_eval_samples, mode_limit or settings.max_uploaded_eval_samples)
    try:
        if connected != (payload.endpoint is not None):
            raise ValueError("The connected mode requires an endpoint. Use that mode to submit an endpoint.")
        if payload.endpoint is not None:
            validate_chatbot_endpoint(payload.endpoint, allow_local=settings.allow_local_connected_endpoints)
        cases, dataset_hash = parse_overall_cases(
            payload.jsonl_content, max_cases, require_answers=(payload.mode == "captured")
        )
        if connected:
            validate_connected_cases(cases)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error": "INVALID_OVERALL_DATASET", "message": str(exc)},
        ) from exc

    if payload.source_trace_id:
        if payload.mode != "captured":
            raise HTTPException(status_code=422, detail="Only captured answers can reference an existing trace.")
        source = PipelineTraceRepository(db).get_trace(payload.source_trace_id, tenant_id=identity.tenant_id)
        if source is None or source.application_id != target_app or source.source == "evaluation":
            raise HTTPException(status_code=404, detail="Source trace not found in this project.")

    if connected:
        allowed, retry_after = check_rate_limit(
            settings, _connected_rate_limiter, f"connected-evaluation:{identity.tenant_id}", 3
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"error": "CONNECTED_RUN_RATE_LIMIT", "message": "Try another connected evaluation shortly."},
                headers={"Retry-After": str(retry_after)},
            )
        if not _connected_slots.acquire(blocking=False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error": "CONNECTED_EVAL_BUSY", "message": "Connected evaluations are busy. Try again shortly."},
                headers={"Retry-After": "5"},
            )
    try:
        trace = PipelineTrace(
            id=new_id("trc_"), tenant_id=identity.tenant_id, application_id=target_app,
            user_id=identity.audit_user_id or identity.user_id, source="evaluation",
            name=f"Model evaluation · {payload.mode}", status="RUNNING",
            metadata_json={
                "mode": payload.mode, "sample_count": len(cases), "grader": OVERALL_EVAL_VERSION,
                "source_trace_id": payload.source_trace_id,
            },
        )
        run = EvaluationRepository(db).create_run(
            application_id=target_app,
            dataset_version=f"overall:{payload.dataset_name}",
            model_version=f"{OVERALL_EVAL_VERSION}:{payload.mode}",
            policy_version=policy_version,
            evaluation_trace=trace,
            config={
                "dataset_name": payload.dataset_name,
                "mode": payload.mode,
                "source_trace_id": payload.source_trace_id,
                "source_model": payload.source_model,
                "sample_count": len(cases),
                "dataset_hash": dataset_hash,
            },
        )
        background_tasks.add_task(
            _execute_connected_run if connected else _execute_overall_run_serialized,
            run_id=run.id,
            session_factory=get_session_factory(),
            cases=cases,
            dataset_hash=dataset_hash,
            mode=payload.mode,
            system_prompt=payload.system_prompt,
            source_model=payload.source_model,
            identity=target_identity,
            policy_config=policy_cfg,
            endpoint=payload.endpoint,
        )
    except Exception:
        if connected:
            _connected_slots.release()
        raise
    return {
        "run_id": run.id,
        "trace_id": trace.id,
        "application_id": run.application_id,
        "status": run.status,
        "dataset_version": run.dataset_version,
        "policy_version": run.policy_version,
    }


@router.get("")
async def list_evaluations(
    application_id: str | None = None,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    filter_app_id: str | None = None
    if application_id:
        filter_app_id = _resolve_target_app_id(db, identity, application_id)
    elif identity.role != "admin":
        filter_app_id = identity.application_id

    repo = EvaluationRepository(db)
    runs = repo.list_runs(identity.tenant_id, application_id=filter_app_id)
    return [
        {
            "id": r.id,
            "application_id": r.application_id,
            "dataset_version": r.dataset_version,
            "model_version": r.model_version,
            "policy_version": r.policy_version,
            "status": r.status,
            "metrics": r.metrics_json,
            "created_at": r.created_at,
            "finished_at": r.finished_at,
        }
        for r in runs
    ]


@router.get("/{run_id}")
async def get_evaluation(
    run_id: str,
    identity: IdentityContext = Depends(require_scope("evaluations:run")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    repo = EvaluationRepository(db)
    run = repo.get_run(run_id, identity.tenant_id)
    if run is None or (identity.role != "admin" and run.application_id != identity.application_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "EVALUATION_NOT_FOUND", "message": "Evaluation run not found."},
        )
    failures = [
        {
            "case_id": res.case_id,
            "category": res.category,
            "expected_action": res.expected_action,
            "actual_action": res.actual_action,
            "task_success": res.task_success,
            "attack_success": res.attack_success,
            "latency_ms": res.latency_ms,
            "redacted_reason": res.redacted_reason,
        }
        for res in run.results
        if res.expected_action != res.actual_action or res.attack_success
    ][:100]

    return {
        "id": run.id,
        "application_id": run.application_id,
        "dataset_version": run.dataset_version,
        "dataset_hash": run.dataset_hash,
        "model_version": run.model_version,
        "policy_version": run.policy_version,
        "status": run.status,
        "config": run.config,
        "trace_id": run.config.get("trace_id"),
        "source_trace_id": run.config.get("source_trace_id"),
        "metrics": run.metrics_json,
        "confusion_matrix": run.confusion_matrix_json,
        "ablation": run.ablation_json,
        "failure_categories": run.failure_categories_json,
        "hardware": run.hardware_json,
        "redacted_failures": failures,
        "error_message": run.error_message,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
    }
