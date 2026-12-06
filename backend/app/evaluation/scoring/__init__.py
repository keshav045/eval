"""Metric specification catalog, score aggregator, and reliability calculator."""

from backend.app.evaluation.scoring.metric_definitions import (
    METRIC_SPECS,
    RAG_EVALUATOR_VERSION,
    build_metric_provenance,
)
from backend.app.evaluation.scoring.score_aggregator import (
    aggregate_rag_pipeline_scores,
    compute_evaluator_reliability,
)

__all__ = [
    "METRIC_SPECS",
    "RAG_EVALUATOR_VERSION",
    "aggregate_rag_pipeline_scores",
    "build_metric_provenance",
    "compute_evaluator_reliability",
]
