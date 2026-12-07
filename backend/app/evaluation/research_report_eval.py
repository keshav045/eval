"""Backward-compatible RAG report audit wrapper delegating to modular RAG Pipeline Evaluator."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import sessionmaker

from backend.app.evaluation.ingestion import load_and_normalize_report
from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.rag_pipeline_eval import (
    evaluate_rag_pipeline,
    execute_rag_pipeline_run,
)
from backend.app.evaluation.scoring.metric_definitions import RAG_EVALUATOR_VERSION


REPORT_AUDIT_VERSION = RAG_EVALUATOR_VERSION


STARTER_RESEARCH_REPORT_JSON: dict[str, Any] = {
    "question": "How long do approved refunds take, and where is the money sent?",
    "answer": "Approved refunds are processed within 7 business days to the original payment method.",
    "sources": [
        {
            "id": "refund-policy",
            "title": "Refund policy",
            "text": "Approved refunds are processed within 7 business days to the original payment method.",
        },
    ],
    "evidence": {
        "refund-excerpt": {
            "source_id": "refund-policy",
            "text": "Approved refunds are processed within 7 business days to the original payment method.",
        },
    },
    "claims": [
        {
            "id": "refund-timing",
            "source_id": "refund-policy",
            "evidence_id": "refund-excerpt",
            "text": "Approved refunds are processed within 7 business days.",
        },
        {
            "id": "refund-destination",
            "source_id": "refund-policy",
            "evidence_id": "refund-excerpt",
            "text": "Approved refunds go to the original payment method.",
        },
    ],
}


def parse_research_report(payload: dict[str, Any] | str) -> tuple[NormalizedResearchReport, str]:
    """Validate and normalize report JSON using Phase 2 ingestion layer."""
    return load_and_normalize_report(payload)


def score_research_report(
    report: NormalizedResearchReport | dict[str, Any],
    report_hash: str,
    *,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
    norm = report if isinstance(report, NormalizedResearchReport) else load_and_normalize_report(report)[0]
    return evaluate_rag_pipeline(
        report=norm,
        report_hash=report_hash,
        expected_question=expected_question,
        required_dimensions=required_dimensions,
    )


def execute_research_report_run(
    *,
    run_id: str,
    session_factory: sessionmaker,
    report: NormalizedResearchReport | dict[str, Any],
    report_hash: str,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
) -> None:
    norm = report if isinstance(report, NormalizedResearchReport) else load_and_normalize_report(report)[0]
    execute_rag_pipeline_run(
        run_id=run_id,
        session_factory=session_factory,
        report=norm,
        report_hash=report_hash,
        expected_question=expected_question,
        required_dimensions=required_dimensions,
    )
