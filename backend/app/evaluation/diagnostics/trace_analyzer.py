"""LangSmith trace analyzer linking planner bugs, rate limits, gaps, and stages (Section 12)."""

from __future__ import annotations

from collections import Counter
import json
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
    "citations",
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

    # Aggregate Retrieval provider rate limits from trace spans or counters
    span_reqs = 0
    span_429s = 0
    requests_observed = rate_limits_observed = False
    verification_inputs: Counter[tuple[str, str]] = Counter()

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
        if type(req_val) is int and req_val >= 0:
            span_reqs += req_val
            requests_observed = True
        if type(rl_val) is int and rl_val >= 0:
            span_429s += rl_val
            rate_limits_observed = True

        # 3. Missing anchors / low coverage / high rejection in verification spans
        if sp.stage == "verification":
            if sp.inputs:
                verification_inputs[(sp.name, json.dumps(sp.inputs, sort_keys=True))] += 1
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

    if not any(sp.stage == "query_planning" for sp in (trace.spans if trace else [])):
        planner = report.counters.get("planner") if isinstance(report.counters, dict) else None
        if isinstance(planner, dict):
            if planner.get("plan_source") == "fallback":
                findings.append(
                    {
                        "id": "trace:planner_fallback:embedded",
                        "category": "trace_diagnostics",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "stage": "query_planning",
                        "span_id": None,
                        "json_path": "counters.planner",
                        "confidence": 0.97,
                        "message": "Query planner fell back to fallback_plan instead of structured comparison decomposition.",
                    }
                )
            obj_labels = [
                str(o.get("label") or o.get("name") or "").strip()
                for o in (planner.get("objectives") or [])
                if isinstance(o, dict)
            ]
            bad_subjects = [
                lbl
                for lbl in obj_labels
                if lbl.lower() in _STANDALONE_DIMENSION_NAMES or ("?" in lbl and len(lbl.split()) >= 6)
            ]
            if bad_subjects:
                findings.append(
                    {
                        "id": "trace:bogus_standalone_subject:embedded",
                        "category": "trace_diagnostics",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "stage": "query_planning",
                        "span_id": None,
                        "json_path": "counters.planner.objectives",
                        "confidence": 0.96,
                        "message": (
                            f"Planner treated non-method/dimension string(s) {bad_subjects} as standalone research subject(s) "
                            "instead of pairing comparison facets per method."
                        ),
                    }
                )

    repeat_count = sum(count - 1 for count in verification_inputs.values())
    if repeat_count:
        findings.append({"id": "trace:repeated_verification", "category": "trace_diagnostics", "stage": "verification",
                         "defect_kind": "quality_warning", "severity": "medium", "json_path": "trace.spans", "confidence": 1.0,
                         "message": f"Trace contains {repeat_count} repeated verification call(s) with identical inputs."})
    total_reqs = span_reqs if requests_observed else report.counters.get("retrieval_requests", report.counters.get("semantic_scholar_requests"))
    total_429s = span_429s if rate_limits_observed else report.counters.get("rate_limited_requests", report.counters.get("semantic_scholar_rate_limited"))
    total_reqs = total_reqs if type(total_reqs) is int and total_reqs >= 0 else None
    total_429s = total_429s if type(total_429s) is int and total_429s >= 0 else None
    rate_limit_ratio = round(total_429s / total_reqs, 4) if total_reqs and total_429s is not None and 0 <= total_429s <= total_reqs else None

    if rate_limit_ratio is not None and rate_limit_ratio >= 0.25:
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
                    f"Severe retrieval provider rate limiting: {total_429s}/{total_reqs} requests "
                    f"({round((rate_limit_ratio or 0.0) * 100, 1)}%) returned HTTP 429."
                ),
            }
        )

    return {
        "trace_present": trace is not None,
        "trace_id": trace.trace_id if trace else None,
        "rate_limited_requests": total_429s,
        "total_retrieval_requests": total_reqs,
        "rate_limit_ratio": rate_limit_ratio,
        "retries": retry_info,
        "performance": perf_info,
        "findings": findings,
    }
