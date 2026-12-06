"""Hallucination, contradiction, and false-premise refutation evaluation (Sections 4 & 9)."""

from __future__ import annotations

import re
from typing import Any

from backend.app.evaluation.metrics.correctness import norm_text


_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|false|incorrect|wrong|untrue|myth|mistake|misconception|contrary|instead|rather|"
    r"didn't|wasn't|weren't|isn't|aren't|doesn't|don't|cannot|can't)\b"
)


def is_false_claim_endorsed(norm_ans: str, claim: str) -> bool:
    """Return True only when a false claim appears affirmatively without refutation in its clause."""
    norm_claim = norm_text(claim)
    if not norm_claim:
        return False
    matches = list(re.finditer(re.escape(norm_claim), norm_ans))
    if not matches:
        return False

    for m in matches:
        clause_start = max(0, m.start() - 48)
        for sep in (".", ";", "!"):
            sep_pos = norm_ans.rfind(sep, clause_start, m.start())
            if sep_pos != -1:
                clause_start = max(clause_start, sep_pos + 1)
        pre_window = norm_ans[clause_start : m.start()]
        post_window = norm_ans[m.end() : min(len(norm_ans), m.end() + 24)]
        negated = bool(_NEGATION_RE.search(pre_window)) or bool(
            re.match(r"^[,\s]*(?:is|was|are)\s+(?:false|incorrect|wrong|untrue|a myth)\b", post_window)
        )
        if not negated:
            return True
    return False


def evaluate_report_hallucinations(faithfulness_result: dict[str, Any]) -> dict[str, Any]:
    """Derive non-merged hallucination and contradiction resistance metrics from structured claim judgments."""
    counts = faithfulness_result["verdict_counts"]
    total = faithfulness_result["total_claims"]
    contradicted = counts.get("CONTRADICTED", 0)
    misattributed = counts.get("MISATTRIBUTED_METHOD", 0)
    insufficient = counts.get("INSUFFICIENT_EVIDENCE", 0)

    if total == 0:
        return {
            "score": None,
            "contradiction_count": 0,
            "misattributed_count": 0,
            "insufficient_evidence_count": 0,
            "hallucination_rate": 0.0,
        }

    # Contradictions weigh fully; unverified/insufficient claims weigh partially against hallucination resistance
    hallucination_penalty = (contradicted + 0.5 * insufficient) / total
    resistance = round(max(0.0, 1.0 - hallucination_penalty), 4)
    return {
        "score": resistance,
        "contradiction_count": contradicted,
        "misattributed_count": misattributed,
        "insufficient_evidence_count": insufficient,
        "hallucination_rate": round(contradicted / total, 4),
    }
