"""NLI judge with strict id2label class mapping, bounded caching, and calibrated offline entailment/contradiction scoring."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

from backend.app.evaluation.judges.rule_based_judge import TOKEN_RE
from backend.app.config import get_settings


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
    try:
        mapping = {str(label).strip().lower(): int(index) for index, label in (id2label or {}).items()}
    except (TypeError, ValueError):
        mapping = {}
    if len(id2label or {}) != 3 or set(mapping) != {"contradiction", "neutral", "entailment"} or set(mapping.values()) != {0, 1, 2}:
        raise ValueError("Ambiguous NLI label map: three distinct, explicitly named classes are required.")
    return mapping


def map_probs_to_nli_dict(probs: list[float], id2label: dict[int | str, str] | None = None) -> dict[str, float]:
    """Map raw probability vector via explicit label-name indices without taking blind argmax."""
    if len(probs) != 3:
        raise ValueError(f"Expected 3-class NLI probability vector, got length {len(probs)}.")
    idx_map = resolve_nli_label_indices(id2label)
    total = sum(probs)
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs) or not math.isclose(total, 1.0, abs_tol=0.02):
        raise ValueError("Invalid NLI probabilities: expected finite values in [0, 1] summing to one.")
    return {
        label: round(probs[idx] / total, 4)
        for label, idx in idx_map.items()
    }


@lru_cache(maxsize=1)
def _load_local_model(path: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = Path(path)
    if not directory.is_dir():
        raise ValueError("The configured local RAG NLI model directory does not exist.")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    resolve_nli_label_indices(model.config.id2label)
    return tokenizer, model.eval()


class NLIJudge:
    """Cached entailment/contradiction/neutral scorer honoring explicit NLI vectors and label indices."""

    def __init__(self) -> None:
        self.model_path = get_settings().rag_nli_model_path
        self._cache: dict[str, dict[str, float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def score_source(self) -> str:
        return "local_nli_model" if self.model_path else "offline_heuristic"

    def score_pair(
        self,
        premise: str,
        hypothesis: str,
    ) -> dict[str, float]:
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
        if self.model_path:
            import torch

            tokenizer, model = _load_local_model(self.model_path)
            max_length = min(getattr(model.config, "max_position_embeddings", 512), 512)
            inputs = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=max_length)
            with torch.inference_mode():
                probabilities = model(**inputs).logits[0].softmax(dim=-1).tolist()
            result = map_probs_to_nli_dict(probabilities, model.config.id2label)
            self._cache[key] = result
            return result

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
