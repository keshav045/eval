"""Section 15 & Section 21 end-to-end regression suite for Mode B RAG + Trace + Reliability APIs."""

from __future__ import annotations

import json
from pathlib import Path


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_mode_b_rag_endpoint_detects_all_15_researchlens_problems_without_person_corruption(
    isolated_client, alpha_admin_headers
):
    report = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_report.json").read_text(encoding="utf-8"))
    trace = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_trace.json").read_text(encoding="utf-8"))

    launch = isolated_client.post(
        "/v1/evaluations/rag",
        headers=alpha_admin_headers,
        json={
            "dataset_name": "researchlens-15-problems",
            "report_json": report,
            "langsmith_trace": trace,
        },
    )
    assert launch.status_code == 202
    detail = isolated_client.get(f"/v1/evaluations/{launch.json()['run_id']}", headers=alpha_admin_headers).json()
    assert detail["status"] == "COMPLETED"

    audit = detail["metrics"]["report_audit"]
    rag_q = detail["metrics"]["rag_quality"]
    trace_d = detail["metrics"]["trace_diagnostics"]
    sys_p = detail["metrics"]["system_performance"]

    # Problem 1 & 2: Must NOT give EXCELLENT/PASS when 93.8% model score coexists with LOW confidence
    assert "Self-RAG" in audit["question"]
    assert "[PERSON_1]" not in audit["question"]
    assert rag_q["upstream_model_score_pct"] == 93.8
    assert rag_q["research_confidence"] == "LOW"
    assert rag_q["grade"] in {"CRITICAL_ISSUES", "FAILED"}

    # Problem 3 & 4: Separate citation resolution/support from attribution accuracy and 34.9% coverage
    assert rag_q["citation_resolution_rate_pct"] == 100.0
    assert rag_q["claim_support_rate_pct"] == 100.0
    assert rag_q["attribution_accuracy_pct"] < 100.0
    assert rag_q["evidence_coverage_pct"] == 34.9

    # Problem 5 & 6: Architecture MISSING & Coverage matrix populated across 6x3 cells
    matrix = rag_q["coverage_matrix"]
    assert matrix["architecture"]["RAG"]["status"] == "MISSING"
    assert matrix["architecture"]["CRAG"]["status"] == "MISSING"
    assert matrix["best_use_scenarios"]["RAG"]["status"] == "MISSING"

    # Problem 7 & 8: Self-RAG via InstructRAG and 11.8% NQ RAG assigned to CRAG detected
    defect_ids = {d["id"] for d in audit["structural_defects"]}
    assert "attribution:claim_method_mismatch:claims[1]" in defect_ids
    assert "benchmark:misattribution:claims[2]" in defect_ids
    assert "benchmark:cross_passage_misattribution:comparisonTable[2].benchmarks" in defect_ids

    # Problem 9 & 10: Author in architectureType & Not established/Not extracted & DESeq2 off-topic
    assert "hygiene:author_in_arch:comparisonTable[0].architectureType" in defect_ids
    assert "hygiene:placeholder:comparisonTable[0].benchmarks" in defect_ids
    assert "hygiene:placeholder:comparisonTable[1].benchmarks" in defect_ids
    assert "relevance:papers[4]" in defect_ids

    # Problems 11-15: LangSmith Trace Diagnostics
    assert trace_d["trace_present"] is True
    assert trace_d["rate_limited_requests"] == 13
    assert trace_d["total_retrieval_requests"] == 23
    assert trace_d["retries"]["ineffective_retries"] == 2
    assert trace_d["retries"]["statements_removed_in_repair"] == 1
    assert sys_p["total_runtime_ms"] == 145600.0
    trace_ids = {f["id"] for f in trace_d["findings"]}
    assert "trace:planner_fallback:sp-plan-1" in trace_ids
    assert "trace:bogus_standalone_subject:sp-plan-1" in trace_ids
    assert "trace:audit_passed_via_statement_pruning" in trace_ids

    # Section 13: Metric provenance populated cleanly with formulas & thresholds
    assert audit["metric_provenance"]["completeness"]["formula"]
    assert audit["metric_provenance"]["context_precision"]["status"] == "NOT_MEASURED"


def test_golden_validation_reliability_benchmark_api(isolated_client, alpha_admin_headers):
    launch = isolated_client.post(
        "/v1/evaluations/reliability",
        headers=alpha_admin_headers,
        json={"dataset_name": "golden-val-run", "split": "validation"},
    )
    assert launch.status_code == 202
    detail = isolated_client.get(f"/v1/evaluations/{launch.json()['run_id']}", headers=alpha_admin_headers).json()
    assert detail["status"] == "COMPLETED"
    rel = detail["metrics"]["evaluation_reliability"]
    assert rel["sample_count"] == 44
    assert rel["precision"] >= 0.90
    assert rel["recall"] >= 0.90
    assert rel["f1"] >= 0.90
    assert rel["false_positive_rate"] <= 0.05
    assert rel["false_negative_rate"] <= 0.10
    assert rel["agreement_with_human"] >= 0.90
