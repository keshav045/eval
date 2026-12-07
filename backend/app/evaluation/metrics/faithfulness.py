"""Claim-level structured NLI faithfulness and 5-way verdict separation (Section 9)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.judges.nli_judge import NLIJudge


def evaluate_faithfulness_claims(
    report: NormalizedResearchReport,
    *,
    nli_judge: NLIJudge | None = None,
    attribution_result: dict[str, Any] | None = None,
    relevance_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate claim-level NLI groundedness, separating the 5 required verdict categories cleanly.

    Categories (never merged):
      1. SUPPORTED
      2. CONTRADICTED
      3. INSUFFICIENT_EVIDENCE
      4. MISATTRIBUTED_METHOD
      5. OFF_TOPIC_IRRELEVANT
    """
    judge = nli_judge or NLIJudge()
    paper_map = {p.paper_id: p for p in report.papers}
    evidence_map = {e.evidence_id: e for e in report.evidence_passages}
    paper_ids = Counter(p.paper_id for p in report.papers)
    evidence_ids = Counter(e.evidence_id for e in report.evidence_passages)
    attr_by_idx = {
        v["claim_index"]: v for v in (attribution_result or {}).get("claim_verdicts", [])
    }
    off_topic_paper_ids = {
        report.papers[int(f["json_path"].split("[")[1].split("]")[0])].paper_id
        for f in (relevance_result or {}).get("findings", [])
        if f.get("json_path", "").startswith("papers[")
    }

    claim_judgments: list[dict[str, Any]] = []
    counts = {
        "SUPPORTED": 0,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
        "MISATTRIBUTED_METHOD": 0,
        "OFF_TOPIC_IRRELEVANT": 0,
    }
    findings: list[dict[str, Any]] = []

    for idx, claim in enumerate(report.claims):
        ev = evidence_map.get(claim.evidence_id) if claim.evidence_id else None
        paper = paper_map.get(claim.paper_id) if claim.paper_id else None
        invalid_link = (
            (claim.paper_id and paper_ids[claim.paper_id] != 1)
            or (claim.evidence_id and evidence_ids[claim.evidence_id] != 1)
            or (ev and claim.paper_id and ev.paper_id != claim.paper_id)
        )
        evidence_text = "" if invalid_link else (ev.text if claim.evidence_id else (paper.abstract if paper else ""))
        nli_probs = judge.score_pair(evidence_text, claim.text) if evidence_text and claim.text else None
        attr_info = attr_by_idx.get(idx, {})
        attr_verdict = attr_info.get("verdict", "UNVERIFIED_SOURCE")

        if invalid_link:
            final_verdict = "INSUFFICIENT_EVIDENCE"
            explanation = "The cited paper or evidence ID is missing, ambiguous, or bound to a different paper."
        elif claim.paper_id and claim.paper_id in off_topic_paper_ids:
            final_verdict = "OFF_TOPIC_IRRELEVANT"
            explanation = "Cited source paper is topically irrelevant to the user's question."
        elif attr_verdict == "MISATTRIBUTED_METHOD":
            final_verdict = "MISATTRIBUTED_METHOD"
            explanation = attr_info.get(
                "explanation",
                "Claim text may match its cited passage, but is assigned to the wrong research method.",
            )
        elif not nli_probs:
            final_verdict = "INSUFFICIENT_EVIDENCE"
            explanation = "No resolved evidence passage or abstract available to verify claim."
        elif nli_probs["contradiction"] >= 0.45 and nli_probs["contradiction"] >= nli_probs["entailment"]:
            final_verdict = "CONTRADICTED"
            explanation = "Evidence passage contradicts the claim."
        elif nli_probs["entailment"] >= 0.55:
            final_verdict = "SUPPORTED"
            explanation = "Claim is entailed by its cited source and attributed to the matching method."
        else:
            final_verdict = "INSUFFICIENT_EVIDENCE"
            explanation = (
                f"Neutral / insufficient entailment (ent={nli_probs['entailment']:.2f}, neu={nli_probs['neutral']:.2f})."
            )

        counts[final_verdict] += 1
        claim_judgments.append(
            {
                "claim_id": claim.claim_id,
                "claim_text": claim.text,
                "evidence_text": evidence_text,
                "citation_id": claim.citation_id,
                "entailment_prob": nli_probs["entailment"] if nli_probs else None,
                "contradiction_prob": nli_probs["contradiction"] if nli_probs else None,
                "neutral_prob": nli_probs["neutral"] if nli_probs else None,
                "score_source": judge.score_source if nli_probs else "not_evaluated",
                "upstream_nli": claim.nli or None,
                "attribution_verdict": attr_verdict,
                "final_verdict": final_verdict,
                "explanation": explanation,
            }
        )

        if final_verdict in {"CONTRADICTED", "INSUFFICIENT_EVIDENCE"}:
            findings.append(
                {
                    "id": f"faithfulness:{final_verdict.lower()}:claims[{idx}]",
                    "category": "faithfulness",
                    "defect_kind": "structural_defect" if final_verdict == "CONTRADICTED" else "quality_warning",
                    "severity": "high" if final_verdict == "CONTRADICTED" else "medium",
                    "json_path": f"claims[{idx}]",
                    "confidence": 0.90,
                    "message": explanation,
                }
            )

    total = len(claim_judgments)
    # Strict groundedness penalizes both contradictions, misattributed sources, and insufficient support
    verifiable = counts["SUPPORTED"] + counts["CONTRADICTED"] + counts["MISATTRIBUTED_METHOD"] + counts["OFF_TOPIC_IRRELEVANT"]
    strict_supported_rate = round(counts["SUPPORTED"] / total, 4) if total > 0 else None

    return {
        "score": strict_supported_rate,
        "total_claims": total,
        "verdict_counts": counts,
        "verdict_rates": {k.lower(): round(v / total, 4) if total > 0 else 0.0 for k, v in counts.items()},
        "verifiable_claims": verifiable,
        "claim_judgments": claim_judgments,
        "findings": findings,
    }
