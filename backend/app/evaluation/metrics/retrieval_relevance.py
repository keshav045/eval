"""Retrieval paper relevance and gold context precision/recall evaluation (Sections 4 & 7)."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedPaper, NormalizedResearchReport
from backend.app.evaluation.judges.rule_based_judge import TOKEN_RE


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "compare", "does", "for",
    "from", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on", "or",
    "paper", "papers", "research", "study", "studies", "that", "the", "their", "this", "to", "with",
}

def _domain_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in _STOPWORDS}


def evaluate_retrieval_relevance(report: NormalizedResearchReport) -> dict[str, Any]:
    """
    Evaluate topical relevance of retrieved papers and table rows, plus gold context precision/recall if labels exist.
    """
    q_tokens = _domain_tokens(report.question)
    findings: list[dict[str, Any]] = []

    paper_map = {p.paper_id: p for p in report.papers}
    assessed = 0
    relevant_count = 0

    def _check_topic(text: str, source: NormalizedPaper | None) -> tuple[bool | None, float, str]:
        if source is not None:
            if source.source_type == "off_topic" or source.is_relevant_gold is False:
                return False, 0.96, "Source is labeled irrelevant."
            if source.is_relevant_gold is True:
                return True, 0.96, ""
            if source.relevance_score is not None and source.relevance_score < 0.35:
                return False, 0.90, f"Low retrieval relevance_score={source.relevance_score:.2f}."
        tokens = _domain_tokens(text)
        if tokens & q_tokens:
            return True, 0.85, ""
        if len(tokens) >= 4 and q_tokens:
            return False, 0.85, "No significant terms overlap with the question."
        return None, 0.0, ""

    for idx, paper in enumerate(report.papers):
        blob = f"{paper.title} {paper.abstract} {paper.text} {paper.method_focus or ''}"
        is_rel, conf, msg = _check_topic(blob, paper)
        if is_rel is None:
            continue
        assessed += 1
        if is_rel:
            relevant_count += 1
        else:
            findings.append(
                {
                    "id": f"relevance:papers[{idx}]",
                    "category": "relevance",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"papers[{idx}]",
                    "confidence": conf,
                    "message": f"Irrelevant paper '{paper.title or paper.paper_id}': {msg}",
                }
            )

    for idx, row in enumerate(report.comparison_table):
        p = paper_map.get(row.paper_id) if row.paper_id else None
        cell_str = " ".join(str(v) for v in row.cells.values() if isinstance(v, str))
        source_text = f"{p.title} {p.abstract} {p.text}".strip() if p else ""
        blob = source_text or f"{row.title} {cell_str}"
        is_rel, conf, msg = _check_topic(blob, p)
        if is_rel is None:
            continue
        assessed += 1
        if is_rel:
            relevant_count += 1
        else:
            findings.append(
                {
                    "id": f"relevance:comparisonTable[{idx}]",
                    "category": "relevance",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"comparisonTable[{idx}]",
                    "confidence": conf,
                    "message": f"Irrelevant table row '{row.title or idx}': {msg}",
                }
            )

    # Context precision / recall when gold relevance labels exist (papers or gold_relevant_ids)
    context_precision: float | None = None
    context_recall: float | None = None
    precision_count = recall_count = true_positives = None
    gold_ids = set(report.gold_relevant_ids)
    labeled_papers = [p for p in report.papers if p.is_relevant_gold is not None]
    labeled_ev = [e for e in report.evidence_passages if e.relevance_label is not None]

    if gold_ids:
        paper_ids = {p.paper_id for p in report.papers}
        passage_ids = {e.evidence_id for e in report.evidence_passages}
        paper_hit = bool(paper_ids & gold_ids)
        passage_hit = bool(passage_ids & gold_ids)
        if (paper_hit and not passage_hit) or not passage_ids:
            retrieved_ids = paper_ids
        elif (passage_hit and not paper_hit) or not paper_ids:
            retrieved_ids = passage_ids
        else:
            retrieved_ids = paper_ids | passage_ids
        true_positives = len(retrieved_ids & gold_ids)
        precision_count = len(retrieved_ids)
        recall_count = len(gold_ids)
        context_precision = round(true_positives / precision_count, 4) if precision_count else None
        context_recall = round(true_positives / recall_count, 4)
    elif labeled_papers:
        tp = sum(1 for p in labeled_papers if p.is_relevant_gold)
        true_positives, precision_count = tp, len(labeled_papers)
        context_precision = round(tp / len(labeled_papers), 4)
    elif labeled_ev:
        tp = sum(1 for e in labeled_ev if e.relevance_label)
        true_positives, precision_count = tp, len(labeled_ev)
        context_precision = round(tp / len(labeled_ev), 4)

    relevance_score = round(relevant_count / assessed, 4) if assessed else None
    return {
        "score": relevance_score,
        "relevant_items": relevant_count,
        "assessed_items": assessed,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "context_true_positives": true_positives,
        "context_precision_denominator": precision_count,
        "context_recall_denominator": recall_count,
        "findings": findings,
    }
