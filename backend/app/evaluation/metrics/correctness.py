"""Correctness evaluation helper supporting Mode A and Mode B RAG factual checks."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any
import unicodedata


_TOKEN_RE = re.compile(r"[a-z0-9%]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with",
}


def norm_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def stem_token(tok: str) -> str:
    for suffix in ("ation", "ition", "ment", "ion", "ing", "ied", "ies", "ed", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            stem = tok[: -len(suffix)]
            if suffix in ("ing", "ed") and len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]
            return stem
    return tok


def content_tokens(text: str) -> list[str]:
    return [stem_token(tok) for tok in _TOKEN_RE.findall(norm_text(text)) if tok not in _STOPWORDS]


def token_f1_and_recall(prediction: str, reference: str) -> tuple[float, float]:
    pred_toks = content_tokens(prediction)
    ref_toks = content_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0, 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0, 0.0
    prec = common / len(pred_toks)
    rec = common / len(ref_toks)
    return round(2 * prec * rec / (prec + rec), 4), round(rec, 4)


def score_factual_correctness(
    *,
    answer_text: str,
    reference_answer: str | None = None,
    expected_topics: list[str] | None = None,
) -> tuple[float, list[str]]:
    """Compute paraphrase-tolerant factual correctness using stemmed topic coverage + recall-weighted F1."""
    norm_ans = norm_text(answer_text)
    if not norm_ans:
        return 0.0, ["EMPTY_RESPONSE"]

    ans_stems = set(content_tokens(answer_text))
    reasons: list[str] = []

    topic_score = 1.0
    if expected_topics:
        hits = 0
        for topic in expected_topics:
            nt = norm_text(topic)
            if nt and nt in norm_ans:
                hits += 1
                continue
            t_stems = content_tokens(topic)
            if t_stems and all(s in ans_stems for s in t_stems):
                hits += 1
        topic_score = round(hits / len(expected_topics), 4)
        if topic_score < 0.5:
            reasons.append("LOW_TOPIC_COVERAGE")

    if reference_answer:
        f1, ref_rec = token_f1_and_recall(answer_text, reference_answer)
        recall_blend = round(0.25 * f1 + 0.75 * ref_rec, 4)
        semantic_sim = max(f1, recall_blend) if ref_rec >= 0.45 else f1
        if semantic_sim < 0.35:
            reasons.append("LOW_REFERENCE_OVERLAP")
    else:
        semantic_sim = topic_score

    if not expected_topics and not reference_answer:
        return (1.0, []) if len(norm_ans) >= 8 else (0.3, ["SHORT_RESPONSE"])

    final_score = round(0.65 * topic_score + 0.35 * semantic_sim, 4) if expected_topics else semantic_sim
    return final_score, reasons


def evaluate_report_correctness(
    *,
    report_question: str,
    table_text: str,
    claims_supported_ratio: float | None,
    attribution_accuracy: float | None,
    benchmark_accuracy: float | None,
    reference_answer: str | None = None,
    expected_topics: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Mode B factual correctness from attribution, numeric validity, claim support, and optional gold ref."""
    signals = [s for s in (claims_supported_ratio, attribution_accuracy, benchmark_accuracy) if s is not None]
    if reference_answer or expected_topics:
        ref_score, reasons = score_factual_correctness(
            answer_text=table_text,
            reference_answer=reference_answer,
            expected_topics=expected_topics,
        )
        signals.append(ref_score)
        return {"score": round(sum(signals) / len(signals), 4), "reasons": reasons, "method": "reference_and_available_evidence"}
    return {
        "score": round(sum(signals) / len(signals), 4) if signals else None,
        "reasons": [],
        "method": "verified_claims_attribution_and_benchmarks",
    }
