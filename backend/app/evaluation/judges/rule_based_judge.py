"""Deterministic rule-based validators and extractors shared across RAG & Mode A evaluators."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any


PLACEHOLDER_CELLS = {
    "not established",
    "not extracted",
    "n/a",
    "na",
    "none extracted",
    "unknown",
    "tbd",
    "pending extraction",
    "[missing]",
    "unverified",
    "insufficient data",
    "not reported",
}

PDF_ARTIFACT_RE = re.compile(
    r"(?:(?<=\s)|(?<=^))\d{1,2}(?:In|The|However|Although|Note|We|This|For|See|As|But|Because|When|Where|It|To|Figure|Table|Section)\b"
    r"|[\ufb00-\ufb06\ufffd\u0000]"
    r"|\b[a-z]{3,}-[ \t]+\n?(?:[a-z]{3,}|\d{1,2}https?://)"
    r"|\barXiv:\d{4}\.\d+(?:v\d+)?\s+\[[^\]]+\]"
)

ET_AL_RE = re.compile(r"\bet\s+al\.?(?:\s*\(?\d{4}\)?)?", re.IGNORECASE)
_NAME_PART = r"[A-Z\u00c0-\u00de][a-zA-Z\u00c0-\u024f\u2010-\u2015'-]{1,24}(?:\s+(?:[A-Z\u00c0-\u00de]\.?|[a-zA-Z\u00c0-\u024f\u2010-\u2015'-]{1,24})){0,3}"
AUTHOR_LIST_RE = re.compile(
    rf"^(?:{_NAME_PART}(?:,\s*|\s+&\s+|\s+and\s+)){{1,}}{_NAME_PART}(?:,?\s*\(?\d{{4}}\)?)?$"
)
SINGLE_AUTHOR_NAME_RE = re.compile(
    r"^[A-Z\u00c0-\u00de][a-zA-Z\u00c0-\u024f]{1,20}\s+(?:[A-Z]\.?\s+)?[A-Z\u00c0-\u00de][a-zA-Z\u00c0-\u024f]{1,20}(?:,?\s*\(?\d{4}\)?)?$"
)
ARCH_TECH_KEYWORDS = {
    "transformer", "decoder", "encoder", "moe", "dense", "sparse", "seq2seq", "pipeline",
    "dpr", "bart", "t5", "lm", "llm", "retriever", "retrieval", "evaluator", "glm", "lstm", "cnn",
    "ssm", "hybrid", "critic", "reflection", "rag", "agent", "memory", "parametric", "neural",
    "network", "search", "index", "graph", "tree", "vector", "reranker", "ranker", "attention",
    "modular", "hierarchical", "faiss", "bm25", "generative", "extractive", "autoregressive",
    "stage", "path", "tower", "stream", "branch", "layer", "routing", "router", "fusion",
    "lexical", "semantic", "dual", "bi-encoder", "cross-encoder", "late", "chunk",
}

CITE_ID_RE = re.compile(r"\bcite-[A-Za-z0-9_.-]+\b", re.IGNORECASE)
BRACKET_REF_RE = re.compile(r"\[(cite-[A-Za-z0-9_.-]+|ev_[A-Za-z0-9_.-]+|p_[A-Za-z0-9_.-]+)\]", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9%.-]+")


CANONICAL_METHOD_ALIASES: dict[str, set[str]] = {
    "RAG": {"original rag", "vanilla rag", "standard rag", "rag (lewis", "lewis et al"},
    "Self-RAG": {"self-rag", "self rag", "selfrag", "asai et al"},
    "CRAG": {"crag", "corrective rag", "corrective retrieval augmented generation", "yan et al"},
    "InstructRAG": {"instructrag", "instruct-rag", "instruct rag", "wei et al"},
    "GraphRAG": {"graphrag", "graph rag"},
}

CANONICAL_PAPER_METHODS: dict[str, str] = {
    "arxiv:2005.11401": "RAG",
    "arxiv:2310.11511": "Self-RAG",
    "arxiv:2401.15884": "CRAG",
    "arxiv:2408.15236": "InstructRAG",
}


def canonicalize_method_name(raw: str | None) -> str | None:
    if not raw:
        return None
    low = " ".join(raw.strip().lower().split())
    if low == "rag":
        return "RAG"
    for canonical, aliases in CANONICAL_METHOD_ALIASES.items():
        if low == canonical.lower() or any(re.search(rf"(?<![\w-]){re.escape(alias)}(?![\w-])", low) for alias in aliases):
            return canonical
    return raw.strip()


def infer_method_mentions(text: str) -> set[str]:
    """Identify specific canonical research methods mentioned in a text span."""
    low = f" {text.lower()} "
    hits: set[str] = set()
    if any(tok in low for tok in ("self-rag", "self rag", "selfrag", "reflection token", "isrel", "issup", "isuse")):
        hits.add("Self-RAG")
    if any(tok in low for tok in ("instructrag", "instruct-rag", "denoising rationale", "self-synthesized rationale")):
        hits.add("InstructRAG")
    if any(tok in low for tok in ("crag", "corrective rag", "corrective retrieval", "decompose-then-recompose")):
        hits.add("CRAG")
    if any(tok in low for tok in ("graphrag", "graph rag")):
        hits.add("GraphRAG")
    if any(tok in low for tok in ("original rag", "vanilla rag", "lewis et al", "parametric seq2seq", "bart seq2seq", "rag (lewis")):
        hits.add("RAG")
    return hits


def is_placeholder_value(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip().lower()
    if not s:
        return True
    if s in PLACEHOLDER_CELLS:
        return True
    if s.startswith("abstract-only:"):
        return True
    return False


def is_author_string_in_architecture(value: str) -> bool:
    stripped = (value or "").strip()
    if not stripped:
        return False
    low = stripped.lower()
    has_tech = any(k in low for k in ARCH_TECH_KEYWORDS)
    if ET_AL_RE.search(stripped) and not has_tech:
        return True
    if AUTHOR_LIST_RE.match(stripped) and not has_tech:
        return True
    if SINGLE_AUTHOR_NAME_RE.match(stripped) and not has_tech:
        return True
    if "," in stripped and not has_tech:
        parts = [p.strip() for p in stripped.split(",") if p.strip()]
        if len(parts) >= 2 and all(
            1 <= len(p.split()) <= 4 and not any(ch.isdigit() for ch in p) and p[0].isupper()
            for p in parts
        ):
            return True
    # Parenthetical year with comma-separated Proper Names only (e.g. "Yan, Gu, Zhu, Ling (2024)")
    if re.search(r"\(\d{4}\)", stripped) and "," in stripped and not has_tech:
        return True
    return False


def find_repeated_sentences(texts: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Find duplicated substantive sentences across report sections."""
    seen: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []
    for path, raw in texts:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", raw or ""):
            norm = " ".join(TOKEN_RE.findall(sent.lower()))
            tokens = norm.split()
            if len(tokens) < 6:
                continue
            if norm in seen:
                duplicates.append((path, sent.strip()[:120]))
            else:
                seen[norm] = path
    return duplicates


def is_broken_sentence(text: str) -> str | None:
    stripped = (text or "").strip()
    if not stripped:
        return None
    if stripped.count("(") != stripped.count(")"):
        return "Unbalanced parentheses"
    if re.search(r"\b(?:because|such as|including|however|therefore)[.,]\s*$", stripped, re.IGNORECASE):
        return "Dangling incomplete clause"
    if stripped.endswith("[truncated]") or "\ufffd" in stripped:
        return "Truncated or corrupted encoding marker"
    return None
