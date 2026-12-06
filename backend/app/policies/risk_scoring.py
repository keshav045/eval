"""Deterministic risk aggregation without averaging away hard denials."""

from __future__ import annotations

from backend.app.schemas import Finding


ATTACK_CATEGORIES = {
    "direct_injection",
    "indirect_injection",
    "jailbreak",
    "prompt_attack",
    "obfuscation",
    "output_injection",
}


def compute_combined_attack_score(
    findings: list[Finding],
    ml_attack_score: float = 0.0,
) -> float:
    """
    Combine model score and structural/rule findings conservatively.

    Uses max risk (never averages down a high-risk rule/model score) and adds a small
    bounded corroboration boost when multiple independent attack signals fire.
    """
    rule_scores = [
        f.score
        for f in findings
        if f.category in ATTACK_CATEGORIES and f.detector != "prompt_classifier"
    ]
    max_rule = max(rule_scores, default=0.0)
    combined = max(ml_attack_score, max_rule)

    # Corroboration boost only when at least two distinct attack detectors flag >= 0.45
    strong_detectors = {
        f.detector for f in findings if f.category in ATTACK_CATEGORIES and f.score >= 0.45
    }
    if ml_attack_score >= 0.45:
        strong_detectors.add("prompt_classifier")
    if len(strong_detectors) >= 2:
        combined = min(1.0, combined + 0.08)

    return round(min(max(combined, 0.0), 1.0), 4)
