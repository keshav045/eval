"""Diagnostics for ineffective retrieval retries and multi-pass citation repair pruning (Section 12)."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport, NormalizedTrace


def analyze_retries_and_repairs(
    report: NormalizedResearchReport,
    trace: NormalizedTrace | None = None,
) -> dict[str, Any]:
    """Detect zero-gain retrieval retry loops and statement pruning between citation audit passes."""
    findings: list[dict[str, Any]] = []
    retry_spans = [
        sp for sp in (trace.spans if trace else [])
        if sp.stage == "retry" or sp.metadata.get("is_retry") is True
    ]

    ineffective_retries = 0
    retry_overhead_ms = 0.0
    for sp in retry_spans:
        dur = sp.duration_ms or 0.0
        retry_overhead_ms += dur
        before = sp.metadata.get("verified_claims_before")
        after = sp.metadata.get("verified_claims_after")
        if isinstance(before, (int, float)) and isinstance(after, (int, float)) and after <= before:
            ineffective_retries += 1
            findings.append(
                {
                    "id": f"trace:ineffective_retry:{sp.span_id}",
                    "category": "trace_diagnostics",
                    "defect_kind": "quality_warning",
                    "severity": "medium",
                    "stage": sp.stage,
                    "span_id": sp.span_id,
                    "json_path": f"trace.spans.{sp.span_id}",
                    "confidence": 0.96,
                    "message": (
                        f"Retrieval retry '{sp.name}' consumed {round(dur / 1000.0, 2)}s "
                        f"with zero additional verified claims ({before} -> {after})."
                    ),
                }
            )

    # Also detect from report counters when trace spans are absent or summarize the loop
    c_retries = report.counters.get("retrieval_retries")
    c_before = report.counters.get("verified_claims_before_retries")
    c_after = report.counters.get("verified_claims_after_retries")
    if isinstance(c_retries, (int, float)) and c_retries > 0 and isinstance(c_before, (int, float)) and isinstance(c_after, (int, float)):
        if c_after <= c_before and ineffective_retries == 0:
            ineffective_retries = int(c_retries)
            findings.append(
                {
                    "id": "trace:ineffective_retry:counters",
                    "category": "trace_diagnostics",
                    "defect_kind": "quality_warning",
                    "severity": "medium",
                    "stage": "retry",
                    "span_id": None,
                    "json_path": "counters",
                    "confidence": 0.95,
                    "message": (
                        f"Retrieval loop ran {int(c_retries)} retries without increasing verified claims "
                        f"({int(c_before)} -> {int(c_after)})."
                    ),
                }
            )

    # Multi-pass citation audit & repair pruning check (Problem 14)
    audit_fail_spans = [
        sp for sp in (trace.spans if trace else [])
        if sp.stage == "audit" and (sp.status == "error" or sp.outputs.get("passed") is False)
    ]
    def removed_count(value: Any) -> int:
        return value if type(value) is int and value >= 0 else 0

    repair_spans = [
        sp for sp in (trace.spans if trace else [])
        if sp.stage == "repair" or removed_count(sp.outputs.get("removed_statements")) > 0
    ]

    pruned_count = report.audit.statements_removed_in_repair
    for sp in repair_spans:
        removed = removed_count(sp.outputs.get("removed_statements"))
        pruned_count = max(pruned_count, removed)
        retry_overhead_ms += sp.duration_ms or 0.0

    if not retry_spans and not repair_spans and report.stages:
        for st in report.stages:
            if not isinstance(st, dict):
                continue
            st_name = str(st.get("name") or "").lower()
            st_dur = st.get("duration_ms")
            if isinstance(st_dur, (int, float)) and st_dur >= 0 and (
                "retry" in st_name or "rewrite_attempt" in st_name or "repair" in st_name
            ):
                retry_overhead_ms += float(st_dur)

    has_stage_retry_dur = any(
        isinstance(st, dict)
        and isinstance(st.get("duration_ms"), (int, float))
        and ("retry" in str(st.get("name") or "").lower() or "rewrite_attempt" in str(st.get("name") or "").lower())
        for st in report.stages
    )

    audit_results = [sp.outputs.get("passed") for sp in (trace.spans if trace else []) if sp.stage == "audit"]
    final_pass = report.audit.final_audit_passed is True or bool(audit_results and audit_results[-1] is True)
    if (audit_fail_spans or report.audit.initial_audit_passed is False) and pruned_count > 0 and final_pass:
        first_span = audit_fail_spans[0].span_id if audit_fail_spans else None
        findings.append(
            {
                "id": "trace:audit_passed_via_statement_pruning",
                "category": "trace_diagnostics",
                "defect_kind": "quality_warning",
                "severity": "medium",
                "stage": "repair",
                "span_id": first_span,
                "json_path": "audit",
                "confidence": 0.95,
                "message": (
                    f"Initial citation audit failed; final audit passed only after removing "
                    f"{pruned_count} statement(s) rather than resolving missing evidence."
                ),
            }
        )

    return {
        "total_retries": max(len(retry_spans), len(report.retry_history), int(c_retries or 0)),
        "ineffective_retries": ineffective_retries,
        "retry_overhead_ms": round(retry_overhead_ms, 2) if (retry_spans or repair_spans or has_stage_retry_dur) else None,
        "statements_removed_in_repair": pruned_count,
        "findings": findings,
    }
