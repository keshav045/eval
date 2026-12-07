"""Phase 3 tests for Research Objective Coverage Matrix and completeness grading (Section 6)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.evaluation.ingestion import load_and_normalize_report
from backend.app.evaluation.metrics import (
    evaluate_benchmark_attribution,
    evaluate_completeness,
    evaluate_method_attribution,
)


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_completeness_matrix_detects_missing_architecture_and_never_trusts_names():
    raw_report = json.loads((FIXTURES_DIR / "researchlens_rag_selfrag_crag_report.json").read_text(encoding="utf-8"))
    report, _ = load_and_normalize_report(raw_report)
    attr = evaluate_method_attribution(report)
    bench = evaluate_benchmark_attribution(report)
    comp = evaluate_completeness(report, attribution_result=attr, benchmark_result=bench)

    matrix = comp["coverage_matrix"]
    assert set(matrix.keys()) == {
        "architecture",
        "retrieval_strategy",
        "hallucination_mitigation",
        "benchmarks",
        "failure_modes",
        "best_use_scenarios",
    }
    for dim in matrix:
        assert set(matrix[dim].keys()) == {"RAG", "Self-RAG", "CRAG"}

    # Architecture has author names in RAG/CRAG and InstructRAG paper in Self-RAG -> cannot pass as SUPPORTED
    assert matrix["architecture"]["RAG"]["status"] == "MISSING"
    assert matrix["architecture"]["CRAG"]["status"] == "MISSING"
    assert matrix["architecture"]["Self-RAG"]["status"] in {"MISSING", "PARTIALLY_SUPPORTED"}

    # Benchmarks: RAG/Self-RAG have 'Not established', CRAG has misattributed 11.8% Lewis 2020 RAG -> ALL MISSING
    assert matrix["benchmarks"]["RAG"]["status"] == "MISSING"
    assert matrix["benchmarks"]["Self-RAG"]["status"] == "MISSING"
    assert matrix["benchmarks"]["CRAG"]["status"] == "MISSING"

    # Best-use scenarios: RAG & Self-RAG 'Not extracted', CRAG supported
    assert matrix["best_use_scenarios"]["RAG"]["status"] == "MISSING"
    assert matrix["best_use_scenarios"]["Self-RAG"]["status"] == "MISSING"
    assert comp["score"] < 0.50


def test_completeness_does_not_trust_optimistic_objective_name_mentions():
    optimistic_but_empty, _ = load_and_normalize_report(
        {
            "question": "Compare RAG and CRAG architecture and benchmarks",
            "objectives": [
                {"name": "Architecture", "status": "COMPLETE"},
                {"name": "Benchmarks", "status": "COMPLETE"},
            ],
            "comparisonTable": [
                {
                    "method": "RAG",
                    "architectureType": "Patrick Lewis et al.",
                    "benchmarks": "Not established",
                },
                {
                    "method": "CRAG",
                    "architectureType": "Not extracted",
                    "benchmarks": "Not applicable to qualitative source",
                },
            ],
        }
    )
    comp = evaluate_completeness(optimistic_but_empty)
    matrix = comp["coverage_matrix"]
    assert matrix["architecture"]["RAG"]["status"] == "MISSING"
    assert matrix["benchmarks"]["CRAG"]["status"] == "NOT_APPLICABLE"
    assert comp["score"] < 0.50


def test_explicit_custom_methods_use_only_declared_targets():
    report, _ = load_and_normalize_report({
        "question": "Compare Scheduled and Threshold inspections.",
        "target_methods": ["Scheduled", "Threshold"],
        "sources": [
            {"id": "guide", "title": "Inspection guide", "method_focus": "scheduled"},
        ],
        "comparison_table": [
            {"method": "SCHEDULED", "paper_id": "guide", "interval": "Each Monday"},
            {"method": "Emergency", "interval": "As needed"},
        ],
    })

    result = evaluate_completeness(report, required_dimensions=["interval"])
    matrix = result["coverage_matrix"]["interval"]
    assert set(matrix) == {"Scheduled", "Threshold"}
    assert matrix["Scheduled"]["status"] in {"SUPPORTED", "PARTIALLY_SUPPORTED"}
    assert matrix["Threshold"]["status"] == "MISSING"
