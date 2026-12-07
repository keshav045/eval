"""Mode B: Unified RAG Pipeline & RAG Report + LangSmith Trace Evaluator."""

from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
import logging
import re
import time
from typing import Any

from sqlalchemy.orm import sessionmaker

from backend.app.config import get_settings
from backend.app.database.repositories import EvaluationRepository
from backend.app.evaluation.benchmark_runner import capture_hardware_info
from backend.app.evaluation.diagnostics import analyze_trace_and_pipeline
from backend.app.evaluation.ingestion import (
    NormalizedResearchReport,
    NormalizedTrace,
    load_and_normalize_report,
    normalize_langsmith_trace,
)
from backend.app.evaluation.judges.nli_judge import NLIJudge
from backend.app.evaluation.judges.llm_judge import LLMJudge
from backend.app.evaluation.metrics import (
    evaluate_benchmark_attribution,
    evaluate_citation_integrity,
    evaluate_completeness,
    evaluate_consistency_and_hygiene,
    evaluate_faithfulness_claims,
    evaluate_method_attribution,
    evaluate_report_correctness,
    evaluate_report_hallucinations,
    evaluate_retrieval_relevance,
)
from backend.app.evaluation.scoring import (
    RAG_EVALUATOR_VERSION,
    aggregate_rag_pipeline_scores,
)
from backend.app.evaluation.scoring.score_aggregator import LEGACY_REPORT_WEIGHTS, RAG_WEIGHTS
from backend.app.security.pii_detector import PiiDetector
from backend.app.security.secret_detector import SecretDetector


logger = logging.getLogger(__name__)
_SHARED_PII_DETECTOR: PiiDetector | None = None
_SHARED_SECRET_DETECTOR: SecretDetector | None = None
_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9_.:/\[\]-]{1,64}$")
_REDACTION_CACHE: dict[str, str] = {}


def _get_detectors() -> tuple[PiiDetector, SecretDetector]:
    global _SHARED_PII_DETECTOR, _SHARED_SECRET_DETECTOR
    if _SHARED_PII_DETECTOR is None:
        _SHARED_PII_DETECTOR = PiiDetector()
    if _SHARED_SECRET_DETECTOR is None:
        _SHARED_SECRET_DETECTOR = SecretDetector()
    return _SHARED_PII_DETECTOR, _SHARED_SECRET_DETECTOR


def redact_sensitive_text(text: str, pii_detector: PiiDetector, secret_detector: SecretDetector) -> str:
    """Redact PII entities and credentials before persisting findings or failure summaries."""
    if not text:
        return ""
    cache_key = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
    cached = _REDACTION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Fast-path skip for Presidio NER on short space-free identifier/path keys with no email '@' and <6 digits.
    skip_presidio = bool(
        _SAFE_IDENT_RE.match(text) and "@" not in text and sum(ch.isdigit() for ch in text) < 6
    )
    sanitized = text if skip_presidio else (pii_detector.scan(text).sanitized_text or text)
    sec_findings = secret_detector.scan([("raw", sanitized)])
    if not sec_findings:
        out = sanitized
    else:
        chars = list(sanitized)
        for finding in sorted(sec_findings, key=lambda f: f.span.start, reverse=True):
            s = max(0, finding.span.start)
            e = min(len(chars), finding.span.end)
            if e > s:
                chars[s:e] = list(f"[{finding.entity_type or 'SECRET'}_REDACTED]")
        out = "".join(chars)

    if len(_REDACTION_CACHE) < 4096:
        _REDACTION_CACHE[cache_key] = out
    return out


def _redact_findings(
    items: list[dict[str, Any]],
    pii_detector: PiiDetector,
    secret_detector: SecretDetector,
) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    recommendations = {
        "method_attribution": "Match the named method to the paper and passage that actually describe it.",
        "benchmark_validation": "Verify the number, benchmark, baseline, and method against the original result.",
        "citation_integrity": "Resolve the reference to a unique source and verify that the evidence belongs to it.",
        "completeness": "Add cited evidence for the missing method and research dimension.",
        "faithfulness": "Attach a passage that directly supports the claim or revise the claim.",
        "relevance": "Replace the source with evidence directly relevant to the research question.",
        "trace_diagnostics": "Inspect the indicated pipeline stage and rerun with corrected inputs or limits.",
    }
    for item in items:
        copy = dict(item)
        copy["id"] = redact_sensitive_text(str(copy.get("id", "")), pii_detector, secret_detector)[:128]
        if copy.get("span_id"):
            copy["span_id"] = redact_sensitive_text(str(copy["span_id"]), pii_detector, secret_detector)
        copy["message"] = redact_sensitive_text(str(copy.get("message", "")), pii_detector, secret_detector)
        copy["json_path"] = redact_sensitive_text(str(copy.get("json_path", "")), pii_detector, secret_detector)
        copy["recommended_fix"] = recommendations.get(copy.get("category"), "Review the reported field against the source export.")
        copy["origin"] = "research_pipeline_trace" if copy.get("category") == "trace_diagnostics" else "submitted_report"
        cleaned.append(copy)
    return cleaned


def evaluate_rag_pipeline(
    report: NormalizedResearchReport,
    report_hash: str,
    *,
    trace: NormalizedTrace | None = None,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
    reference_answer: str | None = None,
    expected_topics: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
    """Run all deterministic, attribution, benchmark, NLI-faithfulness, and trace diagnostics on Mode B input."""
    t0 = time.perf_counter()
    pii_detector, secret_detector = _get_detectors()
    nli_judge = NLIJudge()

    effective_report = report
    if expected_question and expected_question.strip():
        effective_report = report.model_copy(update={"question": expected_question.strip()})

    relevance = evaluate_retrieval_relevance(effective_report)
    attribution = evaluate_method_attribution(effective_report)
    benchmarks = evaluate_benchmark_attribution(effective_report)
    completeness = evaluate_completeness(
        effective_report,
        required_dimensions=required_dimensions,
        attribution_result=attribution,
        benchmark_result=benchmarks,
    )
    faithfulness = evaluate_faithfulness_claims(
        effective_report,
        nli_judge=nli_judge,
        attribution_result=attribution,
        relevance_result=relevance,
    )
    citations = evaluate_citation_integrity(effective_report, faithfulness=faithfulness)
    hallucination = evaluate_report_hallucinations(faithfulness)

    table_blob = " ".join(
        str(v) for row in effective_report.comparison_table for v in row.cells.values() if isinstance(v, str)
    )
    correctness = evaluate_report_correctness(
        report_question=effective_report.question,
        table_text=effective_report.report_text or table_blob,
        claims_supported_ratio=citations["claim_support_rate"],
        attribution_accuracy=attribution["attribution_accuracy"],
        benchmark_accuracy=benchmarks["score"],
        reference_answer=reference_answer,
        expected_topics=expected_topics,
    )
    consistency = evaluate_consistency_and_hygiene(
        effective_report,
        completeness_score=completeness["score"],
    )

    prelim_eval_ms = (time.perf_counter() - t0) * 1000.0
    trace_diag = analyze_trace_and_pipeline(
        effective_report,
        trace,
        evaluator_runtime_ms=prelim_eval_ms,
        nli_cache_stats={"cache_hits": nli_judge.cache_hits, "cache_misses": nli_judge.cache_misses},
    )

    agg = aggregate_rag_pipeline_scores(
        report=effective_report,
        relevance=relevance,
        completeness=completeness,
        attribution=attribution,
        benchmarks=benchmarks,
        citations=citations,
        faithfulness=faithfulness,
        hallucination=hallucination,
        correctness=correctness,
        consistency=consistency,
        trace_diag=trace_diag,
    )

    def _finding_sort_key(item: dict[str, Any]) -> tuple[int, int]:
        sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(str(item.get("severity") or "").lower(), 4)
        is_cell_placeholder = 1 if str(item.get("id") or "").startswith("hygiene:placeholder:") else 0
        return (sev_rank, is_cell_placeholder)

    structural_defects = sorted(
        _redact_findings(agg["structural_defects"], pii_detector, secret_detector),
        key=_finding_sort_key,
    )
    quality_warnings = sorted(
        _redact_findings(agg["quality_warnings"], pii_detector, secret_detector),
        key=_finding_sort_key,
    )
    all_findings = structural_defects + quality_warnings

    failures_counter: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for f in all_findings:
        failures_counter[f["category"]] += 1
        records.append(
            {
                "case_id": f["id"],
                "category": f["category"][:128],
                "expected_action": "PASS",
                "actual_action": "FAIL",
                "task_success": False,
                "attack_success": False,
                "latency_ms": 0.0,
                "redacted_reason": f"[{f['json_path']}] {f['message']}"[:512],
            }
        )

    # Legacy 5-card mapping preserved seamlessly for existing /report-audit consumers
    legacy_dimensions = {
        "completeness": {
            "score_pct": round(completeness["score"] * 100, 1),
            "weight": LEGACY_REPORT_WEIGHTS["completeness"],
            "issues": sum(1 for f in all_findings if f["category"] == "completeness"),
        },
        "relevance": {
            "score_pct": round(relevance["score"] * 100, 1) if relevance["score"] is not None else None,
            "weight": LEGACY_REPORT_WEIGHTS["relevance"],
            "issues": sum(1 for f in all_findings if f["category"] == "relevance"),
        },
        "citation_integrity": {
            "score_pct": round(citations["score"] * 100, 1) if citations["score"] is not None else None,
            "weight": LEGACY_REPORT_WEIGHTS["citation_integrity"],
            "issues": sum(1 for f in all_findings if f["category"] == "citation_integrity"),
        },
        "output_hygiene": {
            "score_pct": round(consistency["output_hygiene_score"] * 100, 1),
            "weight": LEGACY_REPORT_WEIGHTS["output_hygiene"],
            "issues": sum(1 for f in all_findings if f["category"] == "output_hygiene"),
        },
        "consistency": {
            "score_pct": round(consistency["consistency_score"] * 100, 1),
            "weight": LEGACY_REPORT_WEIGHTS["consistency"],
            "issues": sum(1 for f in all_findings if f["category"] == "consistency"),
        },
    }

    clean_question = redact_sensitive_text(effective_report.question, pii_detector, secret_detector)
    clean_warnings = [redact_sensitive_text(w, pii_detector, secret_detector) for w in effective_report.warnings]
    for f in trace_diag["findings"]:
        msg = redact_sensitive_text(f["message"], pii_detector, secret_detector)
        if msg not in clean_warnings:
            clean_warnings.append(msg)

    def _redact_evidence_list(vals: list[str] | None) -> list[str]:
        return [redact_sensitive_text(str(v), pii_detector, secret_detector) for v in (vals or [])]

    redacted_claims = [
        {
            **j,
            "claim_id": redact_sensitive_text(str(j.get("claim_id") or ""), pii_detector, secret_detector),
            "citation_id": redact_sensitive_text(str(j.get("citation_id") or ""), pii_detector, secret_detector),
            "claim_text": redact_sensitive_text(j["claim_text"], pii_detector, secret_detector),
            "evidence_text": redact_sensitive_text(j["evidence_text"], pii_detector, secret_detector)[:360],
            "explanation": redact_sensitive_text(j["explanation"], pii_detector, secret_detector),
        }
        for j in faithfulness["claim_judgments"]
    ]

    redacted_benchmarks = [
        {
            **b,
            "source_paper": redact_sensitive_text(str(b["source_paper"]), pii_detector, secret_detector)
            if b.get("source_paper")
            else None,
            "supporting_passage": redact_sensitive_text(str(b.get("supporting_passage") or ""), pii_detector, secret_detector)[:260]
            if b.get("supporting_passage")
            else None,
            "explanation": redact_sensitive_text(str(b.get("explanation") or ""), pii_detector, secret_detector),
        }
        for b in benchmarks["extracted_benchmarks"]
    ]

    redacted_matrix = {
        dim: {
            method: {
                **cell,
                "evidence_ids": _redact_evidence_list(cell.get("evidence_ids")),
                "explanation": redact_sensitive_text(str(cell.get("explanation") or ""), pii_detector, secret_detector),
            }
            for method, cell in row_map.items()
        }
        for dim, row_map in completeness["coverage_matrix"].items()
    }

    redacted_provenance = {
        k: {
            **prov,
            "evidence_ids": _redact_evidence_list(prov.get("evidence_ids")),
        }
        for k, prov in agg["provenance"].items()
    }

    total_eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    perf_summary = dict(trace_diag["performance"])
    perf_summary["evaluator_runtime_ms"] = total_eval_ms

    manifest = effective_report.manifest or {}
    rag_quality = {
        "overall_rag_score_pct": agg["overall_score_pct"],
        "grade": agg["grade"],
        "upstream_model_score_pct": effective_report.overall_model_score,
        "research_confidence": str(effective_report.research_confidence or effective_report.audit.confidence or "UNKNOWN"),
        "weights": RAG_WEIGHTS,
        "measured_weight": agg["measured_weight"],
        "retrieval_relevance_pct": round(relevance["score"] * 100, 1) if relevance["score"] is not None else None,
        "context_precision_pct": round(relevance["context_precision"] * 100, 1)
        if relevance["context_precision"] is not None
        else None,
        "context_recall_pct": round(relevance["context_recall"] * 100, 1)
        if relevance["context_recall"] is not None
        else None,
        "answer_correctness_pct": round(correctness["score"] * 100, 1) if correctness["score"] is not None else None,
        "completeness_pct": round(completeness["score"] * 100, 1),
        "groundedness_pct": round(faithfulness["score"] * 100, 1) if faithfulness["score"] is not None else None,
        "hallucination_resistance_pct": round(hallucination["score"] * 100, 1)
        if hallucination["score"] is not None
        else None,
        "citation_resolution_rate_pct": round(citations["citation_resolution_rate"] * 100, 1) if citations["citation_resolution_rate"] is not None else None,
        "claim_support_rate_pct": round(citations["claim_support_rate"] * 100, 1) if citations["claim_support_rate"] is not None else None,
        "attribution_accuracy_pct": round(attribution["attribution_accuracy"] * 100, 1) if attribution["attribution_accuracy"] is not None else None,
        "evidence_coverage_pct": round(citations["evidence_coverage"] * 100, 1),
        "benchmark_accuracy_pct": round(benchmarks["score"] * 100, 1) if benchmarks["score"] is not None else None,
        "claim_verdict_counts": faithfulness["verdict_counts"],
        "coverage_matrix": redacted_matrix,
        "claim_judgments": redacted_claims,
        "extracted_benchmarks": redacted_benchmarks,
        "structural_defect_count": len(structural_defects),
        "quality_warning_count": len(quality_warnings),
    }

    report_audit_summary = {
        "grader_version": RAG_EVALUATOR_VERSION,
        "mode": "rag_pipeline",
        "investigation_id": redact_sensitive_text(effective_report.investigation_id, pii_detector, secret_detector),
        "report_status": redact_sensitive_text(effective_report.status, pii_detector, secret_detector),
        "report_hash": report_hash,
        "question": clean_question,
        "writer_model": redact_sensitive_text(str(manifest.get("writer_model") or manifest.get("source_model") or ""), pii_detector, secret_detector) or None,
        "auditor_model": redact_sensitive_text(str(manifest.get("auditor_model") or ""), pii_detector, secret_detector) or None,
        "overall_score_pct": agg["overall_score_pct"],
        "grade": agg["grade"],
        "paper_count": len(effective_report.papers),
        "table_row_count": len(effective_report.comparison_table),
        "research_depth": effective_report.research_depth,
        "weights": LEGACY_REPORT_WEIGHTS,
        "dimensions": legacy_dimensions,
        "warnings": clean_warnings,
        "findings": all_findings[:80],
        "structural_defects": structural_defects[:50],
        "quality_warnings": quality_warnings[:50],
        "metric_provenance": redacted_provenance,
    }

    metrics = {
        "sample_count": len(effective_report.comparison_table) or len(effective_report.papers),
        "latency_p50_ms": perf_summary["total_runtime_ms"],
        "latency_p95_ms": perf_summary["total_runtime_ms"],
        "report_audit": report_audit_summary,
        "rag_quality": rag_quality,
        "trace_diagnostics": {
            "trace_present": trace_diag["trace_present"],
            "trace_id": redact_sensitive_text(str(trace_diag["trace_id"] or ""), pii_detector, secret_detector) or None,
            "rate_limited_requests": trace_diag["rate_limited_requests"],
            "total_retrieval_requests": trace_diag["total_retrieval_requests"],
            "rate_limit_ratio": trace_diag["rate_limit_ratio"],
            "retries": {**trace_diag["retries"], "findings": _redact_findings(trace_diag["retries"]["findings"], pii_detector, secret_detector)},
            "findings": _redact_findings(trace_diag["findings"], pii_detector, secret_detector),
        },
        "system_performance": perf_summary,
    }
    return metrics, dict(failures_counter), records, capture_hardware_info()


def execute_rag_pipeline_run(
    *,
    run_id: str,
    session_factory: sessionmaker,
    report: NormalizedResearchReport,
    report_hash: str,
    trace: NormalizedTrace | None = None,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
    reference_answer: str | None = None,
    expected_topics: list[str] | None = None,
    semantic_judge: bool = False,
) -> None:
    with session_factory() as db:
        repo = EvaluationRepository(db)
        repo.start_run(run_id)
        try:
            metrics, failures, records, hardware = evaluate_rag_pipeline(
                report=report,
                report_hash=report_hash,
                trace=trace,
                expected_question=expected_question,
                required_dimensions=required_dimensions,
                reference_answer=reference_answer,
                expected_topics=expected_topics,
            )
            if semantic_judge:
                try:
                    metrics["semantic_review"] = asyncio.run(_review_answer_relevance(report, expected_question))
                except Exception as exc:
                    logger.warning("Advisory semantic review unavailable (%s)", type(exc).__name__)
                    metrics["semantic_review"] = {"status": "NOT_MEASURED", "reason": "Advisory review unavailable."}
            repo.save_run_results(
                run_id=run_id,
                status="COMPLETED",
                dataset_hash=report_hash,
                metrics=metrics,
                confusion_matrix={},
                ablation={},
                failure_categories=failures,
                hardware=hardware,
                case_results=records,
            )
        except Exception as exc:
            db.rollback()
            logger.error("RAG pipeline evaluation %s failed (%s)", run_id, type(exc).__name__)
            repo.save_run_results(
                run_id=run_id,
                status="FAILED",
                dataset_hash=report_hash,
                metrics={},
                confusion_matrix={},
                ablation={},
                failure_categories={},
                hardware=capture_hardware_info(),
                case_results=[],
                error_message="RAG pipeline evaluation failed during scoring.",
            )


async def _review_answer_relevance(report: NormalizedResearchReport, expected_question: str | None) -> dict[str, Any]:
    settings = get_settings()
    if settings.llm_provider == "mock":
        return {"status": "NOT_MEASURED", "reason": "No semantic judge provider configured."}
    answer = report.report_text or "\n".join(c.text for c in report.claims)
    if not answer or not (expected_question or report.question):
        return {"status": "NOT_MEASURED", "reason": "A question and answer excerpt are required."}
    pii, secrets = _get_detectors()
    judge = LLMJudge(settings=settings)
    result = await judge.judge_structured(
        task_name="report_relevance",
        instruction="Assess how directly the excerpt addresses the question. Select one level: low, partial, or high.",
        untrusted_payload={
            "question": redact_sensitive_text(expected_question or report.question, pii, secrets)[:4000],
            "answer_excerpt": redact_sensitive_text(answer, pii, secrets)[:6000],
        },
        schema={"type": "object", "required": ["relevance"], "additionalProperties": False,
                "properties": {"relevance": {"type": "string", "enum": ["low", "partial", "high"]}}},
        fallback_result={},
    )
    return {"status": "ADVISORY" if result else "NOT_MEASURED", **result, "performance": judge.stats()}


def parse_rag_inputs(
    report_payload: dict[str, Any] | str,
    trace_payload: dict[str, Any] | list[Any] | str | None = None,
) -> tuple[NormalizedResearchReport, str, NormalizedTrace | None]:
    report, report_hash = load_and_normalize_report(report_payload)
    trace = normalize_langsmith_trace(trace_payload) if trace_payload is not None else None
    if trace and trace.investigation_id and report.investigation_id not in {"", "unknown", trace.investigation_id}:
        raise ValueError("The trace investigation ID does not match the report investigation ID.")
    return report, report_hash, trace
