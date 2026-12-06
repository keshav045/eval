"""Citation integrity verification separating resolution, support, attribution, and coverage (Section 10)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.judges.rule_based_judge import (
    CITE_ID_RE,
    CANONICAL_PAPER_METHODS,
    canonicalize_method_name,
    infer_method_mentions,
)


def evaluate_citation_integrity(report: NormalizedResearchReport) -> dict[str, Any]:
    """
    Verify citation resolution, claim support, attribution accuracy, coverage, and namespace isolation.

    Returns exact numerators, denominators, rates, and detailed findings.
    """
    paper_map = {p.paper_id: p for p in report.papers}
    evidence_map = {e.evidence_id: e for e in report.evidence_passages}
    known_claim_ids = {c.citation_id for c in report.claims if c.citation_id}
    findings: list[dict[str, Any]] = []

    resolved_refs = 0
    total_refs = 0
    supported_claims = 0
    total_claims = 0
    attributed_claims = 0
    attributable_claims = 0

    # Track namespace bindings per citation ID so collisions across papers are flagged
    # while explicitly scoped or distinct citation IDs pass cleanly.
    id_bindings: dict[str, set[str]] = defaultdict(set)
    id_locations: dict[str, list[str]] = defaultdict(list)

    for idx, claim in enumerate(report.claims):
        total_claims += 1
        cid = claim.citation_id
        scoped_id = f"{claim.namespace}::{cid}" if claim.namespace else cid

        paper = paper_map.get(claim.paper_id) if claim.paper_id else None
        ev = evidence_map.get(claim.evidence_id) if claim.evidence_id else None

        # Check paper_id and evidence_id resolution
        if claim.paper_id:
            total_refs += 1
            if paper is not None:
                resolved_refs += 1
            else:
                findings.append(
                    {
                        "id": f"citation:unresolved_paper:claims[{idx}]",
                        "category": "citation_integrity",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": f"claims[{idx}].paper_id",
                        "confidence": 0.98,
                        "message": f"Citation '{cid}' references unknown paper_id '{claim.paper_id}'.",
                    }
                )

        if claim.evidence_id:
            total_refs += 1
            if ev is not None:
                resolved_refs += 1
                if claim.paper_id and ev.paper_id and ev.paper_id != claim.paper_id:
                    findings.append(
                        {
                            "id": f"citation:evidence_paper_mismatch:claims[{idx}]",
                            "category": "citation_integrity",
                            "defect_kind": "structural_defect",
                            "severity": "high",
                            "json_path": f"claims[{idx}]",
                            "confidence": 0.96,
                            "message": f"Evidence '{claim.evidence_id}' belongs to paper '{ev.paper_id}', not '{claim.paper_id}'.",
                        }
                    )
            else:
                findings.append(
                    {
                        "id": f"citation:unresolved_evidence:claims[{idx}]",
                        "category": "citation_integrity",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": f"claims[{idx}].evidence_id",
                        "confidence": 0.98,
                        "message": f"Citation '{cid}' references non-existent evidence_id '{claim.evidence_id}'.",
                    }
                )

        if cid and (claim.paper_id or claim.text):
            target = claim.paper_id or claim.text[:80]
            id_bindings[scoped_id].add(target)
            id_locations[scoped_id].append(f"claims[{idx}]")

        # Claim support check
        nli_ent = claim.nli.get("entailment") if claim.nli else None
        nli_con = claim.nli.get("contradiction") if claim.nli else None
        is_supported = claim.supported is True and not (nli_con is not None and nli_ent is not None and nli_con > nli_ent)
        if claim.supported is None and nli_ent is not None:
            is_supported = nli_ent >= 0.5 and (nli_con or 0.0) < nli_ent
        if is_supported:
            supported_claims += 1
        elif claim.supported is False:
            findings.append(
                {
                    "id": f"citation:unsupported_claim:claims[{idx}]",
                    "category": "citation_integrity",
                    "defect_kind": "structural_defect",
                    "severity": "medium",
                    "json_path": f"claims[{idx}]",
                    "confidence": 0.95,
                    "message": f"Cited claim '{cid}' is marked unsupported.",
                }
            )

        # Method attribution accuracy at citation level
        claimed_method = canonicalize_method_name(claim.method)
        source_method: str | None = None
        if paper is not None:
            if paper.method_focus:
                source_method = canonicalize_method_name(paper.method_focus)
            elif paper.canonical_id and paper.canonical_id.lower() in CANONICAL_PAPER_METHODS:
                source_method = CANONICAL_PAPER_METHODS[paper.canonical_id.lower()]
            else:
                mentions = infer_method_mentions(f"{paper.title} {paper.abstract}")
                if len(mentions) == 1:
                    source_method = next(iter(mentions))
        if ev is not None and not source_method and ev.method:
            source_method = canonicalize_method_name(ev.method)

        if claimed_method and source_method:
            attributable_claims += 1
            if claimed_method == source_method:
                attributed_claims += 1
            else:
                findings.append(
                    {
                        "id": f"citation:method_mismatch:claims[{idx}]",
                        "category": "citation_integrity",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": f"claims[{idx}]",
                        "confidence": 0.96,
                        "message": (
                            f"Citation '{cid}' resolves to source paper focusing on '{source_method}', "
                            f"but claim is attributed to '{claimed_method}'."
                        ),
                    }
                )

    # Check comparisonTable citations against known claims/papers & namespace collisions
    for r_idx, row in enumerate(report.comparison_table):
        extracted: list[str] = list(row.citations)
        for v in row.cells.values():
            if isinstance(v, str):
                extracted.extend(CITE_ID_RE.findall(v))
        for cid in dict.fromkeys(extracted):
            total_refs += 1
            scoped_id = f"{row.citation_namespace}::{cid}" if row.citation_namespace else cid
            if row.paper_id:
                id_bindings[scoped_id].add(row.paper_id)
                id_locations[scoped_id].append(f"comparisonTable[{r_idx}]")
            if cid in known_claim_ids or cid in paper_map or cid in evidence_map or row.citation_namespace:
                resolved_refs += 1
            else:
                findings.append(
                    {
                        "id": f"citation:stale_or_unresolved:comparisonTable[{r_idx}]:{cid}",
                        "category": "citation_integrity",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": f"comparisonTable[{r_idx}].citations",
                        "confidence": 0.94,
                        "message": f"Citation badge '{cid}' in comparisonTable[{r_idx}] does not resolve to any claim, evidence, or paper.",
                    }
                )

    collision_count = 0
    for scoped_id, targets in sorted(id_bindings.items()):
        if len(targets) > 1:
            collision_count += 1
            findings.append(
                {
                    "id": f"citation:namespace_collision:{scoped_id}",
                    "category": "citation_integrity",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": ", ".join(id_locations[scoped_id][:3]),
                    "confidence": 0.97,
                    "message": (
                        f"Citation ID '{scoped_id}' is reused across {len(targets)} distinct targets "
                        f"({', '.join(sorted(targets)[:3])}) without namespace scoping."
                    ),
                }
            )

    # Separate rates cleanly (Section 10)
    if total_refs == 0 and report.audit.total_citations:
        resolved_refs = report.audit.supported_citations or 0
        total_refs = report.audit.total_citations
    citation_resolution_rate = round(resolved_refs / total_refs, 4) if total_refs > 0 else 1.0

    if report.audit.supported_citations is not None and report.audit.total_citations and report.audit.total_citations > 0 and total_claims == 0:
        claim_sup_num = report.audit.supported_citations
        claim_sup_den = report.audit.total_citations
    else:
        claim_sup_num = supported_claims
        claim_sup_den = total_claims
    claim_support_rate = round(claim_sup_num / claim_sup_den, 4) if claim_sup_den > 0 else 1.0

    attribution_accuracy = round(attributed_claims / attributable_claims, 4) if attributable_claims > 0 else None

    if report.evidence_coverage is not None:
        evidence_coverage = round(report.evidence_coverage, 4)
    elif report.audit.evidence_coverage is not None:
        evidence_coverage = round(report.audit.evidence_coverage, 4)
    else:
        total_ev_slots = max(len(report.papers) + len(report.comparison_table), 1)
        evidence_coverage = round(min(1.0, len(report.evidence_passages) / total_ev_slots), 4)

    # Aggregate citation integrity sub-score without conflating with research completeness/depth,
    # yet factoring in collisions, unresolved references, and attribution accuracy when present.
    collision_penalty = 0.20 * collision_count
    components = [citation_resolution_rate, claim_support_rate]
    if attribution_accuracy is not None:
        components.append(attribution_accuracy)
    raw_score = (sum(components) / len(components)) - collision_penalty
    score = round(max(0.0, min(1.0, raw_score)), 4)

    return {
        "score": score,
        "citation_resolution_rate": citation_resolution_rate,
        "citation_resolution_numerator": resolved_refs,
        "citation_resolution_denominator": total_refs,
        "claim_support_rate": claim_support_rate,
        "claim_support_numerator": claim_sup_num,
        "claim_support_denominator": claim_sup_den,
        "attribution_accuracy": attribution_accuracy,
        "attribution_numerator": attributed_claims,
        "attribution_denominator": attributable_claims,
        "evidence_coverage": evidence_coverage,
        "collision_count": collision_count,
        "findings": findings,
    }
