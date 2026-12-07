"""Score aggregator producing separated RAG Quality, Evaluation Reliability, and Performance summaries."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.metrics.security_metrics import wilson_ci
from backend.app.evaluation.scoring.metric_definitions import RAG_EVALUATOR_VERSION, build_metric_provenance


RAG_WEIGHTS: dict[str, float] = {
    "completeness": 0.22,
    "retrieval_relevance": 0.14,
    "method_attribution": 0.16,
    "benchmark_validation": 0.12,
    "faithfulness": 0.14,
    "citation_integrity": 0.10,
    "output_hygiene": 0.06,
    "consistency": 0.06,
}

# Backwards-compatible 5 summary dimensions alongside rich RAG Quality quadrant
LEGACY_REPORT_WEIGHTS: dict[str, float] = {
    "completeness": 0.25,
    "relevance": 0.25,
    "citation_integrity": 0.20,
    "output_hygiene": 0.15,
    "consistency": 0.15,
}


def compute_evaluator_reliability(
    labeled_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compute evaluator Precision, Recall, F1, FPR, FNR, and human-label agreement from golden fixtures.

    Each item expects {'expected_issue': bool, 'detected_issue': bool, optional 'expected_label', 'predicted_label'}.
    """
    tp = fp = fn = tn = 0
    label_exact = 0
    label_total = 0

    for item in labeled_outcomes:
        exp = bool(item["expected_issue"])
        pred = bool(item["detected_issue"])
        if exp and pred:
            tp += 1
        elif not exp and pred:
            fp += 1
        elif exp and not pred:
            fn += 1
        else:
            tn += 1

        if item.get("expected_label") is not None and item.get("predicted_label") is not None:
            label_total += 1
            exp_lbl = str(item["expected_label"]).lower()
            pred_list = [str(lbl).lower() for lbl in (item.get("predicted_labels") or [item["predicted_label"]])]
            if exp_lbl == str(item["predicted_label"]).lower() or exp_lbl in pred_list:
                label_exact += 1

    total = len(labeled_outcomes)
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    f1 = round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) else 0.0
    fnr = round(fn / (fn + tp), 4) if (fn + tp) else 0.0
    agreement = round((tp + tn) / total, 4) if total else 0.0

    return {
        "evaluator_version": RAG_EVALUATOR_VERSION,
        "sample_count": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "precision_ci95": list(wilson_ci(tp, tp + fp)),
        "recall": recall,
        "recall_ci95": list(wilson_ci(tp, tp + fn)),
        "f1": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "agreement_with_human": agreement,
        "fine_grained_label_accuracy": round(label_exact / label_total, 4) if label_total else None,
        "thresholds": {
            "min_f1": 0.85,
            "max_fpr": 0.10,
            "max_fnr": 0.15,
        },
        "formula": "Binary issue-detection TP/FP/FN/TN vs human-labeled golden fixtures.",
    }


def aggregate_rag_pipeline_scores(
    *,
    report: NormalizedResearchReport,
    relevance: dict[str, Any],
    completeness: dict[str, Any],
    attribution: dict[str, Any],
    benchmarks: dict[str, Any],
    citations: dict[str, Any],
    faithfulness: dict[str, Any],
    hallucination: dict[str, Any],
    correctness: dict[str, Any],
    consistency: dict[str, Any],
    trace_diag: dict[str, Any],
) -> dict[str, Any]:
    """Assemble transparent RAG Quality, System Performance, and legacy compatibility views."""
    faith_score = faithfulness["score"]
    bench_score = benchmarks["score"]

    score_map = {
        "completeness": completeness["score"],
        "retrieval_relevance": relevance["score"],
        "method_attribution": attribution["score"],
        "benchmark_validation": bench_score,
        "faithfulness": faith_score,
        "citation_integrity": citations["score"],
        "output_hygiene": consistency["output_hygiene_score"],
        "consistency": consistency["consistency_score"],
    }
    measured_weight = sum(RAG_WEIGHTS[k] for k, score in score_map.items() if score is not None)
    overall_pct = round(sum(score * RAG_WEIGHTS[k] for k, score in score_map.items() if score is not None) / measured_weight * 100, 1)

    structural_defects = (
        [f for f in relevance["findings"] if f.get("defect_kind") == "structural_defect"]
        + [f for f in completeness["findings"] if f.get("defect_kind") == "structural_defect"]
        + [f for f in attribution["findings"] if f.get("defect_kind") == "structural_defect"]
        + [f for f in benchmarks["findings"] if f.get("defect_kind") == "structural_defect"]
        + [f for f in citations["findings"] if f.get("defect_kind") == "structural_defect"]
        + [f for f in faithfulness["findings"] if f.get("defect_kind") == "structural_defect"]
        + list(consistency["structural_defects"])
        + [f for f in trace_diag["findings"] if f.get("defect_kind") == "structural_defect"]
    )
    quality_warnings = (
        [f for f in attribution["findings"] if f.get("defect_kind") != "structural_defect"]
        + [f for f in benchmarks["findings"] if f.get("defect_kind") != "structural_defect"]
        + [f for f in faithfulness["findings"] if f.get("defect_kind") != "structural_defect"]
        + list(consistency["quality_warnings"])
        + [f for f in trace_diag["findings"] if f.get("defect_kind") != "structural_defect"]
    )

    critical_defects = [f for f in structural_defects if f.get("severity") in {"critical", "high"}]
    low_confidence = str(report.research_confidence or report.audit.confidence or "").strip().lower() in {
        "low", "very low", "poor"
    }
    has_attribution_or_bench_error = any(
        f["category"] in {"method_attribution", "benchmark_validation"} and f.get("severity") in {"critical", "high"}
        for f in structural_defects
    )
    has_degradation = bool(
        (trace_diag.get("rate_limit_ratio") or 0.0) >= 0.25
        or any("pdf_degraded" in f["id"] or "surfaced_warning" in f["id"] for f in quality_warnings)
    )

    # Guard against misleading "EXCELLENT" / "PASS" verdicts (Section 13 & Problem #1)
    if critical_defects or low_confidence or has_attribution_or_bench_error or completeness["score"] < 0.70:
        if overall_pct < 55.0 or len(critical_defects) >= 4 or has_attribution_or_bench_error:
            grade = "FAILED" if overall_pct < 55.0 else "CRITICAL_ISSUES"
        else:
            grade = "DEGRADED"
    elif overall_pct >= 85.0 and measured_weight >= 0.99 and not has_degradation and not structural_defects:
        grade = "PASS"
    elif overall_pct >= 70.0 and not has_degradation:
        grade = "NEEDS_REVIEW"
    else:
        grade = "DEGRADED"

    # Build full metric provenance dictionary (Section 13)
    ev_ids = [e.evidence_id for e in report.evidence_passages[:10]]
    provenance = {
        "retrieval_relevance": build_metric_provenance(
            "retrieval_relevance",
            score_pct=round(relevance["score"] * 100, 1) if relevance["score"] is not None else None,
            numerator=relevance["relevant_items"],
            denominator=relevance["assessed_items"],
            evidence_ids=[p.paper_id for p in report.papers[:8]],
        ),
        "context_precision": build_metric_provenance(
            "context_precision",
            score_pct=round(relevance["context_precision"] * 100, 1) if relevance["context_precision"] is not None else None,
            numerator=relevance["context_true_positives"] if relevance["context_precision"] is not None else None,
            denominator=relevance["context_precision_denominator"],
            status="SCORED" if relevance["context_precision"] is not None else "NOT_MEASURED",
        ),
        "context_recall": build_metric_provenance(
            "context_recall",
            score_pct=round(relevance["context_recall"] * 100, 1) if relevance["context_recall"] is not None else None,
            numerator=relevance["context_true_positives"] if relevance["context_recall"] is not None else None,
            denominator=relevance["context_recall_denominator"],
            status="SCORED" if relevance["context_recall"] is not None else "NOT_MEASURED",
        ),
        "correctness": build_metric_provenance(
            "correctness",
            score_pct=round(correctness["score"] * 100, 1) if correctness["score"] is not None else None,
            sample_count=len(report.claims) or len(report.comparison_table),
            evidence_ids=ev_ids,
        ),
        "completeness": build_metric_provenance(
            "completeness",
            score_pct=round(completeness["score"] * 100, 1),
            numerator=completeness["supported_cells"],
            denominator=completeness["total_cells"],
            sample_count=completeness["total_cells"] or len(report.objectives),
        ),
        "groundedness": build_metric_provenance(
            "faithfulness",
            score_pct=round(faithfulness["score"] * 100, 1) if faithfulness["score"] is not None else None,
            numerator=faithfulness["verdict_counts"]["SUPPORTED"],
            denominator=faithfulness["total_claims"],
            evidence_ids=ev_ids,
        ),
        "hallucination_resistance": build_metric_provenance(
            "hallucination_resistance",
            score_pct=round(hallucination["score"] * 100, 1) if hallucination["score"] is not None else None,
            numerator=faithfulness["total_claims"] - hallucination["contradiction_count"] - 0.5 * hallucination["insufficient_evidence_count"],
            denominator=faithfulness["total_claims"],
            evidence_ids=ev_ids,
        ),
        "citation_resolution_rate": build_metric_provenance(
            "citation_resolution_rate",
            score_pct=round(citations["citation_resolution_rate"] * 100, 1) if citations["citation_resolution_rate"] is not None else None,
            numerator=citations["citation_resolution_numerator"],
            denominator=citations["citation_resolution_denominator"],
        ),
        "claim_support_rate": build_metric_provenance(
            "claim_support_rate",
            score_pct=round(citations["claim_support_rate"] * 100, 1) if citations["claim_support_rate"] is not None else None,
            numerator=citations["claim_support_numerator"],
            denominator=citations["claim_support_denominator"],
        ),
        "attribution_accuracy": build_metric_provenance(
            "attribution_accuracy",
            score_pct=round(attribution["attribution_accuracy"] * 100, 1) if attribution["attribution_accuracy"] is not None else None,
            numerator=attribution["correctly_attributed_claims"],
            denominator=attribution["checked_claims"] or None,
            sample_count=attribution["checked_claims"] + len(report.comparison_table),
        ),
        "evidence_coverage": build_metric_provenance(
            "evidence_coverage",
            score_pct=round(citations["evidence_coverage"] * 100, 1),
            sample_count=len(report.claims) or len(report.comparison_table),
        ),
        "benchmark_validation": build_metric_provenance(
            "benchmark_validation",
            score_pct=round(benchmarks["score"] * 100, 1) if benchmarks["score"] is not None else None,
            numerator=benchmarks["verified_benchmarks"],
            denominator=benchmarks["total_benchmarks"],
        ),
        "output_hygiene": build_metric_provenance(
            "output_hygiene",
            score_pct=round(consistency["output_hygiene_score"] * 100, 1),
            sample_count=len(report.comparison_table),
        ),
        "consistency": build_metric_provenance(
            "consistency",
            score_pct=round(consistency["consistency_score"] * 100, 1),
            numerator=consistency["checks_passed"],
            denominator=consistency["checks_total"],
        ),
    }

    return {
        "overall_score_pct": overall_pct,
        "measured_weight": round(measured_weight, 4),
        "grade": grade,
        "structural_defects": structural_defects,
        "quality_warnings": quality_warnings,
        "provenance": provenance,
    }
