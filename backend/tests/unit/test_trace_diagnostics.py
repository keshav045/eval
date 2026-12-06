"""Phase 4 tests for LangSmith trace diagnostics, zero-gain retries, rate limits, and 145.6s bottleneck detection."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.evaluation.diagnostics import analyze_trace_and_pipeline
from backend.app.evaluation.ingestion import load_and_normalize_report, normalize_langsmith_trace


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_trace_analyzer_detects_problems_11_through_15():
    raw_report = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_report.json").read_text(encoding="utf-8"))
    raw_trace = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_trace.json").read_text(encoding="utf-8"))

    report, _ = load_and_normalize_report(raw_report)
    trace = normalize_langsmith_trace(raw_trace)
    diag = analyze_trace_and_pipeline(report, trace, evaluator_runtime_ms=14.2)

    finding_ids = {f["id"] for f in diag["findings"]}
    # Problem 11: fallback planner + standalone Architecture subject
    assert "trace:planner_fallback:sp-plan-1" in finding_ids
    assert "trace:bogus_standalone_subject:sp-plan-1" in finding_ids
    # Problem 12: 2 retries with 0 new verified claims
    assert diag["retries"]["ineffective_retries"] == 2
    assert "trace:ineffective_retry:sp-ret-2" in finding_ids
    assert "trace:ineffective_retry:sp-ret-3" in finding_ids
    # Problem 13: 13/23 Semantic Scholar rate-limited
    assert diag["rate_limited_requests"] == 13
    assert diag["total_retrieval_requests"] == 23
    assert diag["rate_limit_ratio"] == round(13 / 23, 4)
    assert "trace:provider_rate_limit_bottleneck" in finding_ids
    # Problem 14: initial citation audit fail + second pass after pruning 1 statement
    assert "trace:audit_passed_via_statement_pruning" in finding_ids
    assert diag["retries"]["statements_removed_in_repair"] == 1
    # Problem 15: ~145.6s total runtime + bottleneck breakdown
    assert diag["performance"]["total_runtime_ms"] == 145600.0
    assert diag["performance"]["retrieval_latency_ms"] == 99500.0
    assert diag["performance"]["token_usage"]["total_tokens"] == 22610
    assert any(b["stage"] == "retrieval" for b in diag["performance"]["bottlenecks"])
    # Unresolved mandatory gaps at generation
    assert "trace:generated_with_unresolved_gaps:sp-gen-1" in finding_ids
