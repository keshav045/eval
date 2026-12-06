"""Ingestion package for ResearchLens reports and LangSmith traces."""

from backend.app.evaluation.ingestion.json_loader import (
    MAX_REPORT_BYTES,
    detect_prompt_injection_in_data,
    load_and_normalize_report,
    sanitize_untrusted_text,
)
from backend.app.evaluation.ingestion.schema_validator import (
    NormalizedAudit,
    NormalizedClaim,
    NormalizedEvidence,
    NormalizedObjective,
    NormalizedPaper,
    NormalizedResearchReport,
    NormalizedTableRow,
    NormalizedTrace,
    NormalizedTraceSpan,
)
from backend.app.evaluation.ingestion.trace_normalizer import normalize_langsmith_trace

__all__ = [
    "MAX_REPORT_BYTES",
    "NormalizedAudit",
    "NormalizedClaim",
    "NormalizedEvidence",
    "NormalizedObjective",
    "NormalizedPaper",
    "NormalizedResearchReport",
    "NormalizedTableRow",
    "NormalizedTrace",
    "NormalizedTraceSpan",
    "detect_prompt_injection_in_data",
    "load_and_normalize_report",
    "normalize_langsmith_trace",
    "sanitize_untrusted_text",
]
