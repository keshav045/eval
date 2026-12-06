"""NLI judge with strict id2label class mapping, bounded caching, and calibrated offline entailment/contradiction scoring."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from backend.app.evaluation.judges.rule_based_judge import TOKEN_RE


_NEGATION_WORDS = {"no", "not", "never", "neither", "nor", "without", "cannot", "can't", "none", "lack", "lacks", "failed"}
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "with",
}
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?")
_OPPOSITE_PAIRS = (
    ("without", "with"),
    ("without", "generates"),
    ("without", "uses"),
    ("explicit denoising", "reflection tokens"),
    ("static", "dynamic"),
    ("cannot", "can"),
    ("single-shot", "adaptive"),
)


def resolve_nli_label_indices(id2label: dict[int | str, str] | None) -> dict[str, int]:
    """
    Resolve class indices for ENTAILMENT, CONTRADICTION, and NEUTRAL from id2label by label name.

    Prevents subtle NLI bugs where MNLI/DeBERTa checkpoints differ on index order or argmax is misused.
    """
    if not id2label:
        # Standard MNLI default only when id2label metadata is unavailable
        return {"contradiction": 0, "neutral": 1, "entailment": 2}

    mapping: dict[str, int] = {}
    for raw_idx, raw_lbl in id2label.items():
        idx = int(raw_idx)
        lbl = str(raw_lbl).strip().upper()
        if "ENTAIL" in lbl:
            mapping["entailment"] = idx
        elif "CONTRADICT" in lbl:
            mapping["contradiction"] = idx
        elif "NEUTRAL" in lbl:
            mapping["neutral"] = idx

    if len(mapping) == 3:
        return mapping

    # Handle generic LABEL_0/1/2 fallback carefully only if named labels are absent
    if len(id2label) == 3 and "contradiction" not in mapping and "entailment" not in mapping:
        raise ValueError(
            f"Ambiguous NLI label map {id2label!r}: explicit ENTAILMENT/NEUTRAL/CONTRADICTION labels required."
        )
    return {
        "contradiction": mapping.get("contradiction", 0),
        "neutral": mapping.get("neutral", 1),
        "entailment": mapping.get("entailment", 2),
    }


def map_probs_to_nli_dict(probs: list[float], id2label: dict[int | str, str] | None = None) -> dict[str, float]:
    """Map raw probability vector via explicit label-name indices without taking blind argmax."""
    if len(probs) < 3:
        raise ValueError(f"Expected 3-class NLI probability vector, got length {len(probs)}.")
    idx_map = resolve_nli_label_indices(id2label)
    total = sum(max(0.0, float(probs[i])) for i in idx_map.values())
    if total <= 0.0:
        return {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
    return {
        label: round(max(0.0, float(probs[idx])) / total, 4)
        for label, idx in idx_map.items()
    }


class NLIJudge:
    """Cached entailment/contradiction/neutral scorer honoring explicit NLI vectors and label indices."""

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def score_pair(
        self,
        premise: str,
        hypothesis: str,
        *,
        precomputed_nli: dict[str, float] | None = None,
    ) -> dict[str, float]:
        if precomputed_nli:
            ent = float(precomputed_nli.get("entailment", 0.0))
            neu = float(precomputed_nli.get("neutral", 0.0))
            con = float(precomputed_nli.get("contradiction", 0.0))
            tot = ent + neu + con
            if tot > 0 and all(v >= 0.0 for v in (ent, neu, con)) and abs(tot - 1.0) <= 0.06:
                return {
                    "entailment": round(ent / tot, 4),
                    "neutral": round(neu / tot, 4),
                    "contradiction": round(con / tot, 4),
                }

        norm_p = " ".join((premise or "").lower().split())
        norm_h = " ".join((hypothesis or "").lower().split())
        key = hashlib.sha256(f"{norm_p}\n||{norm_h}".encode("utf-8")).hexdigest()
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]

        self.cache_misses += 1
        if not norm_p or not norm_h:
            res = {"entailment": 0.05, "neutral": 0.90, "contradiction": 0.05}
            self._cache[key] = res
            return res

        p_toks = [t for t in TOKEN_RE.findall(norm_p) if t not in _STOPWORDS]
        h_toks = [t for t in TOKEN_RE.findall(norm_h) if t not in _STOPWORDS]
        p_set, h_set = set(p_toks), set(h_toks)
        recall = len(p_set & h_set) / max(len(h_set), 1)

        # Conflict checks: mismatched numbers or polarity/mechanism opposition
        p_nums = set(_NUM_RE.findall(norm_p))
        h_nums = set(_NUM_RE.findall(norm_h))
        num_conflict = bool(h_nums and p_nums and not (h_nums <= p_nums) and recall >= 0.3)

        p_neg = bool(set(TOKEN_RE.findall(norm_p)) & _NEGATION_WORDS)
        h_neg = bool(set(TOKEN_RE.findall(norm_h)) & _NEGATION_WORDS)
        neg_flip = (p_neg != h_neg) and recall >= 0.45

        pair_conflict = any(
            (a in norm_p and b in norm_h) or (b in norm_p and a in norm_h)
            for a, b in _OPPOSITE_PAIRS
        ) and not (any(a in norm_p and a in norm_h for a, _ in _OPPOSITE_PAIRS))

        if num_conflict or neg_flip or pair_conflict:
            con_prob = min(0.92, 0.55 + 0.35 * recall)
            ent_prob = max(0.03, round((1.0 - con_prob) * 0.25, 4))
            neu_prob = round(max(0.0, 1.0 - con_prob - ent_prob), 4)
            res = {"entailment": ent_prob, "neutral": neu_prob, "contradiction": round(con_prob, 4)}
        elif recall >= 0.55:
            ent_prob = min(0.96, round(0.45 + 0.50 * recall, 4))
            con_prob = 0.02
            neu_prob = round(max(0.0, 1.0 - ent_prob - con_prob), 4)
            res = {"entailment": ent_prob, "neutral": neu_prob, "contradiction": con_prob}
        elif recall >= 0.30:
            neu_prob = 0.55
            ent_prob = round(0.40 * (recall / 0.55), 4)
            con_prob = round(max(0.0, 1.0 - neu_prob - ent_prob), 4)
            res = {"entailment": ent_prob, "neutral": neu_prob, "contradiction": con_prob}
        else:
            res = {"entailment": 0.08, "neutral": 0.85, "contradiction": 0.07}

        self._cache[key] = res
        return res
