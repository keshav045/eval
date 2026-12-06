"""Retrieval paper relevance and gold context precision/recall evaluation (Sections 4 & 7)."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.judges.rule_based_judge import TOKEN_RE


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "compare", "does", "for",
    "from", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on", "or",
    "paper", "papers", "research", "study", "studies", "that", "the", "their", "this", "to", "with",
}

_AI_CONCEPT_CLUSTER = {
    "rag", "retrieval", "augmented", "generation", "self-rag", "crag", "corrective",
    "instructrag", "llm", "language", "model", "models", "benchmark", "hallucination",
    "dpr", "bart", "t5", "question", "answering", "qa", "wikipedia", "reasoning",
    "grpo", "finetuning", "transformer", "transformers",
}

_BIO_OFFTOPIC_TERMS = {
    "deseq2", "rna-seq", "rnaseq", "differential expression", "differential gene expression",
    "transcriptome", "transcriptomic", "gene expression", "ensembl", "bioconductor", "count matrix",
    "genomics", "proteomics", "microarray",
}

_BIO_QUESTION_TERMS = {"deseq2", "rna", "rna-seq", "rnaseq", "gene", "genomics", "transcriptome", "bioconductor"}


def _domain_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in _STOPWORDS}


def evaluate_retrieval_relevance(report: NormalizedResearchReport) -> dict[str, Any]:
    """
    Evaluate topical relevance of retrieved papers and table rows, plus gold context precision/recall if labels exist.
    """
    q_tokens = _domain_tokens(report.question)
    q_is_bio = bool(q_tokens & _BIO_QUESTION_TERMS)
    q_is_ai = bool(q_tokens & _AI_CONCEPT_CLUSTER)
    findings: list[dict[str, Any]] = []

    paper_map = {p.paper_id: p for p in report.papers}
    assessed = 0
    relevant_count = 0

    def _check_topic(text: str, explicit_score: float | None, source_type: str | None = None) -> tuple[bool, float, str]:
        low = text.lower()
        t_toks = _domain_tokens(text)
        bio_hits = [term for term in _BIO_OFFTOPIC_TERMS if term in low]
        if (bio_hits and not q_is_bio) or source_type == "off_topic":
            return False, 0.96, f"Off-topic bioinformatics/unrelated paper ({', '.join(bio_hits[:3]) or 'off_topic'})."
        if explicit_score is not None and explicit_score < 0.35:
            return False, 0.90, f"Low retrieval relevance_score={explicit_score:.2f}."
        if t_toks & q_tokens:
            return True, 0.90, ""
        if q_is_ai and (t_toks & _AI_CONCEPT_CLUSTER):
            return True, 0.85, ""
        if len(t_toks) >= 4:
            return False, 0.80, "Zero domain overlap with investigation question."
        return True, 0.65, ""

    for idx, paper in enumerate(report.papers):
        assessed += 1
        blob = f"{paper.title} {paper.abstract} {paper.method_focus or ''}"
        is_rel, conf, msg = _check_topic(blob, paper.relevance_score, paper.source_type)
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
        assessed += 1
        p = paper_map.get(row.paper_id) if row.paper_id else None
        cell_str = " ".join(str(v) for v in row.cells.values() if isinstance(v, str))
        blob = f"{row.title} {cell_str} {p.title if p else ''} {p.abstract if p else ''}"
        is_rel, conf, msg = _check_topic(blob, p.relevance_score if p else None, p.source_type if p else None)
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
    gold_ids = set(report.gold_relevant_ids)
    labeled_papers = [p for p in report.papers if p.is_relevant_gold is not None]
    labeled_ev = [e for e in report.evidence_passages if e.relevance_label is not None]

    if gold_ids:
        retrieved_ids = {p.paper_id for p in report.papers} | {e.evidence_id for e in report.evidence_passages}
        tp = len(retrieved_ids & gold_ids)
        context_precision = round(tp / len(retrieved_ids), 4) if retrieved_ids else 0.0
        context_recall = round(tp / len(gold_ids), 4) if gold_ids else None
    elif labeled_papers:
        tp = sum(1 for p in labeled_papers if p.is_relevant_gold)
        context_precision = round(tp / len(labeled_papers), 4)
    elif labeled_ev:
        tp = sum(1 for e in labeled_ev if e.relevance_label)
        context_precision = round(tp / len(labeled_ev), 4)

    relevance_score = round(relevant_count / assessed, 4) if assessed > 0 else 0.0
    return {
        "score": relevance_score,
        "relevant_items": relevant_count,
        "assessed_items": assessed,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "findings": findings,
    }
