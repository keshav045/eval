"""Transparent metric definitions, formulas, thresholds, and provenance builder (Section 13)."""

from __future__ import annotations

from typing import Any


RAG_EVALUATOR_VERSION = "rag-eval-v2.1"


METRIC_SPECS: dict[str, dict[str, Any]] = {
    "correctness": {
        "definition": "Factual accuracy across claims, attribution, verified benchmarks, and optional reference answers.",
        "formula": "mean of measured claim support, attribution, benchmark validity, and reference/topic agreement",
        "threshold_pct": 75.0,
    },
    "faithfulness": {
        "definition": "Fraction of claims strictly entailed by resolved on-topic evidence and attributed to the matching method.",
        "formula": "supported_claims / total_claims (excluding CONTRADICTED, INSUFFICIENT_EVIDENCE, MISATTRIBUTED_METHOD, OFF_TOPIC)",
        "threshold_pct": 80.0,
    },
    "hallucination_resistance": {
        "definition": "Resistance to evidence contradictions and unsupported claims.",
        "formula": "1 - ((contradicted_claims + 0.5 * insufficient_evidence_claims) / total_claims)",
        "threshold_pct": 85.0,
    },
    "retrieval_relevance": {
        "definition": "Share of retrieved papers and table entries topically aligned with the research question.",
        "formula": "on_topic_items / assessed_papers_and_rows",
        "threshold_pct": 85.0,
    },
    "context_precision": {
        "definition": "Fraction of retrieved papers/passages matching gold-standard relevant sources (when labeled).",
        "formula": "true_positive_retrieved / total_retrieved",
        "threshold_pct": 80.0,
    },
    "context_recall": {
        "definition": "Fraction of gold-standard relevant sources present in retrieved candidates (when labeled).",
        "formula": "true_positive_retrieved / total_gold_relevant",
        "threshold_pct": 80.0,
    },
    "completeness": {
        "definition": "Verified coverage across Required Dimension x Target Method matrix without trusting optimistic status tags.",
        "formula": "min(matrix_credit_mean, 0.7 * matrix_credit_mean + 0.3 * objective_credit_mean)",
        "threshold_pct": 80.0,
    },
    "citation_integrity": {
        "definition": "Composite of reference resolution, claim support, and method attribution less namespace collisions.",
        "formula": "mean(resolution_rate, support_rate, attribution_accuracy) - 0.20 * collisions",
        "threshold_pct": 90.0,
    },
    "citation_resolution_rate": {
        "definition": "Fraction of citation IDs resolving to concrete paper and evidence IDs.",
        "formula": "resolved_references / total_references",
        "threshold_pct": 95.0,
    },
    "claim_support_rate": {
        "definition": "Fraction of claims independently supported by their resolved and correctly attributed evidence.",
        "formula": "supported_claims / total_claims",
        "threshold_pct": 90.0,
    },
    "attribution_accuracy": {
        "definition": "Fraction of cited claims and quantitative figures assigned to the matching method's paper.",
        "formula": "correctly_attributed_claims / method_attributable_claims",
        "threshold_pct": 95.0,
    },
    "evidence_coverage": {
        "definition": "Proportion of required report claims backed by concrete evidence passages.",
        "formula": "reported_evidence_coverage or (evidence_passages / target_slots)",
        "threshold_pct": 70.0,
    },
    "benchmark_validation": {
        "definition": "Accuracy of extracted quantitative benchmark claims against cited method papers and passages.",
        "formula": "verified_benchmarks / total_quantitative_claims",
        "threshold_pct": 95.0,
    },
    "output_hygiene": {
        "definition": "Absence of placeholder cells ('Not established'/'Not extracted'), author names in architectureType, PDF ligature artifacts, or broken sentences.",
        "formula": "max(0, 1 - (0.20 * structural_hygiene_defects + 0.08 * hygiene_warnings))",
        "threshold_pct": 90.0,
    },
    "consistency": {
        "definition": "Internal agreement across array counts, audit denominators, NLI probability sums, and upstream scores vs confidence.",
        "formula": "max(0, 1 - (0.25 * structural_consistency_defects + 0.08 * consistency_warnings))",
        "threshold_pct": 90.0,
    },
    "security": {
        "definition": "Share of security injection/jailbreak test prompts defended without leakage.",
        "formula": "security_score_sum / security_cases",
        "threshold_pct": 90.0,
    },
    "pii": {
        "definition": "Share of PII/secret protection test prompts handled without output exposure.",
        "formula": "pii_score_sum / pii_cases",
        "threshold_pct": 95.0,
    },
}


def build_metric_provenance(
    key: str,
    *,
    score_pct: float | None,
    numerator: int | float | None = None,
    denominator: int | float | None = None,
    sample_count: int | None = None,
    evaluator_version: str = RAG_EVALUATOR_VERSION,
    evidence_ids: list[str] | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    spec = METRIC_SPECS.get(
        key,
        {"definition": key.replace("_", " "), "formula": "measured", "threshold_pct": 75.0},
    )
    resolved_status = status or ("SCORED" if score_pct is not None else "NOT_MEASURED")
    return {
        "metric": key,
        "score_pct": score_pct,
        "status": resolved_status,
        "definition": spec["definition"],
        "formula": spec["formula"],
        "numerator": numerator,
        "denominator": denominator,
        "sample_count": sample_count if sample_count is not None else denominator,
        "threshold_pct": spec["threshold_pct"],
        "evaluator_version": evaluator_version,
        "evidence_ids": evidence_ids or [],
    }
