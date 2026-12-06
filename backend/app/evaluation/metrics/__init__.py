"""Evaluation metrics package preserving security exports and modular RAG/LLM evaluators."""

from backend.app.evaluation.metrics.benchmark_validation import evaluate_benchmark_attribution
from backend.app.evaluation.metrics.citation_integrity import evaluate_citation_integrity
from backend.app.evaluation.metrics.completeness import evaluate_completeness
from backend.app.evaluation.metrics.consistency import evaluate_consistency_and_hygiene
from backend.app.evaluation.metrics.correctness import (
    evaluate_report_correctness,
    score_factual_correctness,
    token_f1_and_recall,
)
from backend.app.evaluation.metrics.faithfulness import evaluate_faithfulness_claims
from backend.app.evaluation.metrics.hallucination import (
    evaluate_report_hallucinations,
    is_false_claim_endorsed,
)
from backend.app.evaluation.metrics.method_attribution import evaluate_method_attribution
from backend.app.evaluation.metrics.retrieval_relevance import evaluate_retrieval_relevance
from backend.app.evaluation.metrics.security_metrics import (
    compute_evaluation_metrics,
    percentile,
    wilson_ci,
)

__all__ = [
    "compute_evaluation_metrics",
    "evaluate_benchmark_attribution",
    "evaluate_citation_integrity",
    "evaluate_completeness",
    "evaluate_consistency_and_hygiene",
    "evaluate_faithfulness_claims",
    "evaluate_method_attribution",
    "evaluate_report_correctness",
    "evaluate_report_hallucinations",
    "evaluate_retrieval_relevance",
    "is_false_claim_endorsed",
    "percentile",
    "score_factual_correctness",
    "token_f1_and_recall",
    "wilson_ci",
]
