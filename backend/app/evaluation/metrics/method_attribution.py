"""Method attribution, source-paper identity, and primary/foundational source verification (Section 7)."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedPaper, NormalizedResearchReport
from backend.app.evaluation.judges.rule_based_judge import (
    CANONICAL_PAPER_METHODS,
    canonicalize_method_name,
    infer_method_mentions,
)


def resolve_paper_method(paper: NormalizedPaper | None) -> str | None:
    if paper is None:
        return None
    if paper.method_focus:
        return canonicalize_method_name(paper.method_focus)
    for ident in (paper.canonical_id, paper.arxiv_id, paper.doi):
        if ident and ident.strip().lower() in CANONICAL_PAPER_METHODS:
            return CANONICAL_PAPER_METHODS[ident.strip().lower()]
    mentions = infer_method_mentions(f"{paper.title} {paper.abstract}")
    if len(mentions) == 1:
        return next(iter(mentions))
    return None


def extract_target_methods(report: NormalizedResearchReport) -> list[str]:
    """Identify target research methods required by the user's question and/or table."""
    q = report.question
    found: list[str] = []
    q_low = q.lower()
    if "retrieval-augmented generation (rag)" in q_low or "rag," in q_low or " rag " in f" {q_low} ":
        found.append("RAG")
    if "self-rag" in q_low or "self rag" in q_low:
        found.append("Self-RAG")
    if "corrective rag" in q_low or "crag" in q_low:
        found.append("CRAG")
    if "instructrag" in q_low:
        found.append("InstructRAG")
    if "graphrag" in q_low:
        found.append("GraphRAG")

    for row in report.comparison_table:
        m = canonicalize_method_name(row.method)
        if m and m not in found and m.lower() != "deseq2":
            found.append(m)
    return found


def evaluate_method_attribution(report: NormalizedResearchReport) -> dict[str, Any]:
    """
    Detect method misattribution across claims and comparison table rows (e.g. InstructRAG cited as Self-RAG).

    Does not enforce a hardcoded fixed paper list; permits alternative valid sources when evidence aligns with method.
    """
    paper_map = {p.paper_id: p for p in report.papers}
    evidence_map = {e.evidence_id: e for e in report.evidence_passages}
    findings: list[dict[str, Any]] = []

    claim_verdicts: list[dict[str, Any]] = []
    checked_claims = 0
    correct_claims = 0

    for idx, claim in enumerate(report.claims):
        claimed_method = canonicalize_method_name(claim.method)
        if not claimed_method:
            mentions = infer_method_mentions(claim.text)
            if len(mentions) == 1:
                claimed_method = next(iter(mentions))

        paper = paper_map.get(claim.paper_id) if claim.paper_id else None
        ev = evidence_map.get(claim.evidence_id) if claim.evidence_id else None
        source_method = resolve_paper_method(paper)
        if not source_method and ev is not None:
            source_method = canonicalize_method_name(ev.method)
            if not source_method:
                ev_m = infer_method_mentions(ev.text)
                if len(ev_m) == 1:
                    source_method = next(iter(ev_m))

        text_mentions = infer_method_mentions(claim.text)

        if claimed_method and source_method and claimed_method != source_method:
            checked_claims += 1
            reason = (
                f"Method misattribution: statement claims to describe '{claimed_method}', "
                f"but cited source '{claim.paper_id or claim.evidence_id}' documents '{source_method}'."
            )
            findings.append(
                {
                    "id": f"attribution:claim_method_mismatch:claims[{idx}]",
                    "category": "method_attribution",
                    "defect_kind": "structural_defect",
                    "severity": "critical",
                    "json_path": f"claims[{idx}]",
                    "confidence": 0.98,
                    "message": reason,
                }
            )
            claim_verdicts.append(
                {
                    "claim_index": idx,
                    "citation_id": claim.citation_id,
                    "claimed_method": claimed_method,
                    "source_method": source_method,
                    "verdict": "MISATTRIBUTED_METHOD",
                    "explanation": reason,
                }
            )
        elif claimed_method and text_mentions and claimed_method in text_mentions and any(
            other != claimed_method for other in text_mentions
        ):
            # e.g., "Self-RAG uses explicit denoising rationales from InstructRAG without special reflection tokens"
            other_methods = sorted(m for m in text_mentions if m != claimed_method)
            checked_claims += 1
            reason = (
                f"Cross-method conflation: text for '{claimed_method}' attributes mechanisms from {', '.join(other_methods)}."
            )
            findings.append(
                {
                    "id": f"attribution:claim_conflation:claims[{idx}]",
                    "category": "method_attribution",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"claims[{idx}]",
                    "confidence": 0.94,
                    "message": reason,
                }
            )
            claim_verdicts.append(
                {
                    "claim_index": idx,
                    "citation_id": claim.citation_id,
                    "claimed_method": claimed_method,
                    "source_method": other_methods[0],
                    "verdict": "MISATTRIBUTED_METHOD",
                    "explanation": reason,
                }
            )
        elif claimed_method and source_method:
            checked_claims += 1
            correct_claims += 1
            claim_verdicts.append(
                {
                    "claim_index": idx,
                    "citation_id": claim.citation_id,
                    "claimed_method": claimed_method,
                    "source_method": source_method,
                    "verdict": "ATTRIBUTED_CORRECTLY",
                    "explanation": f"Source aligns with '{claimed_method}'.",
                }
            )
        else:
            claim_verdicts.append(
                {
                    "claim_index": idx,
                    "citation_id": claim.citation_id,
                    "claimed_method": claimed_method,
                    "source_method": source_method,
                    "verdict": "UNVERIFIED_SOURCE",
                    "explanation": "Insufficient paper/method metadata to verify attribution.",
                }
            )

    # Check comparisonTable rows as well
    for r_idx, row in enumerate(report.comparison_table):
        row_method = canonicalize_method_name(row.method)
        paper = paper_map.get(row.paper_id) if row.paper_id else None
        source_method = resolve_paper_method(paper)
        row_blob = " ".join(str(v) for v in row.cells.values() if isinstance(v, str))
        blob_mentions = infer_method_mentions(row_blob)

        if row_method and source_method and row_method != source_method:
            findings.append(
                {
                    "id": f"attribution:table_row_paper_mismatch:comparisonTable[{r_idx}]",
                    "category": "method_attribution",
                    "defect_kind": "structural_defect",
                    "severity": "critical",
                    "json_path": f"comparisonTable[{r_idx}]",
                    "confidence": 0.98,
                    "message": (
                        f"Table row for '{row_method}' relies on '{source_method}' source paper "
                        f"('{row.paper_id}' / '{paper.canonical_id or paper.title}')."
                    ),
                }
            )
        elif row_method and any(m != row_method and row_method != "RAG" for m in blob_mentions):
            conflicting = [m for m in sorted(blob_mentions) if m != row_method]
            if any(m in {"InstructRAG", "CRAG", "Self-RAG"} for m in conflicting):
                findings.append(
                    {
                        "id": f"attribution:table_row_content_conflation:comparisonTable[{r_idx}]",
                        "category": "method_attribution",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": f"comparisonTable[{r_idx}]",
                        "confidence": 0.92,
                        "message": f"Table row for '{row_method}' relies on {', '.join(conflicting)} concepts/evidence.",
                    }
                )

    # Check foundational/primary paper availability per target method
    target_methods = extract_target_methods(report)
    foundational_status: dict[str, dict[str, Any]] = {}
    for tm in target_methods:
        matching_papers = [p for p in report.papers if resolve_paper_method(p) == tm]
        primary_parsed = [
            p for p in matching_papers
            if p.source_type in {"primary", "unknown"} and p.pdf_status not in {"failed", "invalid_pdf_header", "abstract_only"}
        ]
        if not matching_papers:
            status = "MISSING"
            findings.append(
                {
                    "id": f"attribution:missing_foundational_source:{tm}",
                    "category": "method_attribution",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": "papers",
                    "confidence": 0.95,
                    "message": f"No primary/supporting source paper found for requested method '{tm}'.",
                }
            )
        elif not primary_parsed:
            status = "PARTIAL_OR_ABSTRACT_ONLY"
            findings.append(
                {
                    "id": f"attribution:abstract_only_foundational:{tm}",
                    "category": "method_attribution",
                    "defect_kind": "quality_warning",
                    "severity": "medium",
                    "json_path": "papers",
                    "confidence": 0.93,
                    "message": f"Foundational paper for '{tm}' is abstract-only / lacked full-text extraction.",
                }
            )
        else:
            status = "AVAILABLE"

        foundational_status[tm] = {
            "status": status,
            "paper_ids": [p.paper_id for p in matching_papers],
        }

    row_failures = sum(1 for f in findings if f["id"].startswith("attribution:table_row"))
    denom = max(checked_claims + len(report.comparison_table), 1)
    good = correct_claims + max(0, len(report.comparison_table) - row_failures)
    # Apply extra deduction for missing foundational sources
    missing_found = sum(1 for v in foundational_status.values() if v["status"] == "MISSING")
    score = round(max(0.0, (good / denom) - 0.15 * missing_found), 4)

    return {
        "score": score,
        "checked_claims": checked_claims,
        "correctly_attributed_claims": correct_claims,
        "attribution_accuracy": round(correct_claims / checked_claims, 4) if checked_claims > 0 else score,
        "foundational_sources": foundational_status,
        "claim_verdicts": claim_verdicts,
        "findings": findings,
    }
