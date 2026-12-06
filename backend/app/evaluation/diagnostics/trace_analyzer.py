"""LangSmith trace analyzer linking planner bugs, rate limits, gaps, and stages (Section 12)."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.diagnostics.performance_analyzer import analyze_pipeline_performance
from backend.app.evaluation.diagnostics.retry_analyzer import analyze_retries_and_repairs
from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport, NormalizedTrace


_STANDALONE_DIMENSION_NAMES = {
    "architecture",
    "retrieval",
    "retrieval strategies",
    "hallucination",
    "hallucination reduction",
    "benchmarks",
    "quantitative benchmarks",
    "limitations",
    "failure modes",
}


def analyze_trace_and_pipeline(
    report: NormalizedResearchReport,
    trace: NormalizedTrace | None = None,
    *,
    evaluator_runtime_ms: float | None = None,
    judge_stats: dict[str, Any] | None = None,
    nli_cache_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Inspect LangSmith trace spans and pipeline telemetry; link anomalies to concrete stages."""
    retry_info = analyze_retries_and_repairs(report, trace)
    perf_info = analyze_pipeline_performance(
        report,
        trace,
        evaluator_runtime_ms=evaluator_runtime_ms,
        judge_stats=judge_stats,
        nli_cache_stats=nli_cache_stats,
        retry_overhead_ms=retry_info["retry_overhead_ms"],
    )

    findings: list[dict[str, Any]] = list(retry_info["findings"])

    # Aggregate Semantic Scholar / provider rate limits from trace spans or counters
    span_reqs = 0
    span_429s = 0

    for sp in (trace.spans if trace else []):
        # 1. Query planner fallback & invalid standalone objective decomposition (Problem 11)
        if sp.stage == "query_planning":
            if sp.outputs.get("fallback_plan_used") is True:
                findings.append(
                    {
                        "id": f"trace:planner_fallback:{sp.span_id}",
                        "category": "trace_diagnostics",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "stage": sp.stage,
                        "span_id": sp.span_id,
                        "json_path": f"trace.spans.{sp.span_id}",
                        "confidence": 0.97,
                        "message": "Query planner fell back to fallback_plan instead of structured comparison decomposition.",
                    }
                )
            subjects = [str(s).strip() for s in (sp.outputs.get("planned_subjects") or [])]
            bad_subjects = [s for s in subjects if s.lower() in _STANDALONE_DIMENSION_NAMES]
            if bad_subjects:
                findings.append(
                    {
                        "id": f"trace:bogus_standalone_subject:{sp.span_id}",
                        "category": "trace_diagnostics",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "stage": sp.stage,
                        "span_id": sp.span_id,
                        "json_path": f"trace.spans.{sp.span_id}",
                        "confidence": 0.97,
                        "message": (
                            f"Planner treated comparison dimension(s) {bad_subjects} as standalone research subject(s) "
                            "instead of pairing them per method."
                        ),
                    }
                )

        # 2. Provider rate limit aggregation
        req_val = sp.metadata.get("requests_total")
        rl_val = sp.metadata.get("rate_limited_429")
        if isinstance(req_val, (int, float)):
            span_reqs += int(req_val)
        if isinstance(rl_val, (int, float)):
            span_429s += int(rl_val)

        # 3. Missing anchors / low coverage / high rejection in verification spans
        if sp.stage == "verification":
            cov = sp.outputs.get("evidence_coverage")
            if isinstance(cov, (int, float)) and cov < 0.5:
                findings.append(
                    {
                        "id": f"trace:low_evidence_coverage:{sp.span_id}",
                        "category": "trace_diagnostics",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "stage": sp.stage,
                        "span_id": sp.span_id,
                        "json_path": f"trace.spans.{sp.span_id}",
                        "confidence": 0.96,
                        "message": f"Evidence verification covered only {round(float(cov) * 100, 1)}% of required groundings.",
                    }
                )

        # 4. Report generation despite unresolved mandatory gaps
        if sp.stage == "generation":
            gaps = sp.outputs.get("unresolved_gaps") or []
            if gaps:
                findings.append(
                    {
                        "id": f"trace:generated_with_unresolved_gaps:{sp.span_id}",
                        "category": "trace_diagnostics",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "stage": sp.stage,
                        "span_id": sp.span_id,
                        "json_path": f"trace.spans.{sp.span_id}",
                        "confidence": 0.96,
                        "message": f"Final report synthesized despite unresolved mandatory gaps: {', '.join(map(str, gaps))}.",
                    }
                )

        # 5. Any explicit stage failure span
        if (sp.status == "error" or sp.error) and sp.stage != "audit":
            findings.append(
                {
                    "id": f"trace:stage_error:{sp.span_id}",
                    "category": "trace_diagnostics",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "stage": sp.stage,
                    "span_id": sp.span_id,
                    "json_path": f"trace.spans.{sp.span_id}",
                    "confidence": 0.99,
                    "message": f"Trace stage '{sp.stage}' failed ({sp.error or 'error status'}).",
                }
            )

    total_reqs = span_reqs if span_reqs > 0 else int(report.counters.get("semantic_scholar_requests") or 0)
    total_429s = span_429s if span_429s > 0 else int(report.counters.get("semantic_scholar_rate_limited") or 0)
    rate_limit_ratio = round(total_429s / total_reqs, 4) if total_reqs > 0 else None

    if total_reqs > 0 and total_429s > 0 and (rate_limit_ratio or 0.0) >= 0.25:
        findings.append(
            {
                "id": "trace:provider_rate_limit_bottleneck",
                "category": "trace_diagnostics",
                "defect_kind": "quality_warning",
                "severity": "high",
                "stage": "retrieval",
                "span_id": None,
                "json_path": "trace.retrieval",
                "confidence": 0.98,
                "message": (
                    f"Severe Semantic Scholar rate-limit degradation: {total_429s}/{total_reqs} requests "
                    f"({round((rate_limit_ratio or 0.0) * 100, 1)}%) returned HTTP 429."
                ),
            }
        )

    return {
        "trace_present": trace is not None,
        "trace_id": trace.trace_id if trace else None,
        "rate_limited_requests": total_429s if total_reqs > 0 else None,
        "total_retrieval_requests": total_reqs if total_reqs > 0 else None,
        "rate_limit_ratio": rate_limit_ratio,
        "retries": retry_info,
        "performance": perf_info,
        "findings": findings,
    }
