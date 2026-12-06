"""Structured RAG and ResearchLens investigation report evaluator (completeness, relevance, citations, hygiene, consistency)."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import sessionmaker

from backend.app.database.repositories import EvaluationRepository
from backend.app.evaluation.benchmark_runner import capture_hardware_info
from backend.app.security.pii_detector import PiiDetector
from backend.app.security.secret_detector import SecretDetector


logger = logging.getLogger(__name__)
REPORT_AUDIT_VERSION = "research-report-v1"

REPORT_WEIGHTS: dict[str, float] = {
    "completeness": 0.25,
    "relevance": 0.25,
    "citation_integrity": 0.20,
    "output_hygiene": 0.15,
    "consistency": 0.15,
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "compare", "does", "for",
    "from", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on", "or",
    "paper", "papers", "research", "study", "studies", "that", "the", "their", "these",
    "this", "to", "use", "using", "what", "when", "where", "which", "with", "analysis",
}

_AI_CONCEPT_CLUSTER = {
    "llm", "llms", "language", "model", "models", "reasoning", "grpo", "rl", "rlvr",
    "rlhf", "ppo", "sft", "finetune", "finetuning", "fine-tuning", "training", "post-training",
    "transformer", "transformers", "attention", "cot", "chain-of-thought", "prompt",
    "prompts", "rag", "retrieval", "benchmark", "benchmarks", "gsm8k", "math", "eval",
    "evaluation", "alignment", "hallucination", "distillation", "deepseek", "token",
    "tokens", "policy", "reward", "failure", "failures", "architecture", "decoder",
}

_BIO_OFFTOPIC_TERMS = {
    "deseq2", "rna-seq", "rnaseq", "differential expression", "transcriptome",
    "transcriptomic", "gene expression", "ensembl", "bioconductor", "count matrix",
    "genomics", "proteomics", "pcr", "microarray", "allele",
}

_BIO_QUESTION_TERMS = {
    "bioinformatics", "bioconductor", "deseq2", "rna", "rna-seq", "rnaseq", "gene",
    "genes", "genomic", "genomics", "transcriptome", "differential", "expression",
    "protein", "biology", "clinical", "medical", "cell", "cells",
}

_PLACEHOLDER_CELLS = {
    "not extracted",
    "n/a",
    "na",
    "none extracted",
    "unknown",
    "tbd",
    "pending extraction",
    "[missing]",
}

# Merged PDF footnote/section markers directly glued to Capitalized prose words, e.g. "finetune 1In practice"
_PDF_ARTIFACT_RE = re.compile(
    r"(?:(?<=\s)|(?<=^))\d{1,2}(?:In|The|However|Although|Note|We|This|For|See|As|But|Because|When|Where|It|To|Figure|Table|Section)\b"
    r"|[\ufb00-\ufb06\u0000]"
    r"|\b[a-z]{3,}-[ \t]+\n?[a-z]{3,}\b"
)

_ET_AL_RE = re.compile(r"\bet\s+al\.?(?:\s*\(?\d{4}\)?)?", re.IGNORECASE)
_AUTHOR_LIST_RE = re.compile(
    r"^(?:[A-Z][a-zA-Z-]{1,20}(?:\s+[A-Z]\.?)?(?:,\s*|\s+&\s+|\s+and\s+)){2,}[A-Z][a-zA-Z-]{1,20}(?:,?\s*\(?\d{4}\)?)?$"
)
_CITE_ID_RE = re.compile(r"\bcite-[A-Za-z0-9_.-]+\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9-]+")

_DEGRADATION_KEYWORDS = (
    "429",
    "too many requests",
    "rate limit",
    "invalid pdf header",
    "abstract-only",
    "abstract only",
    "timed out",
    "timeout",
    "quota",
    "failed to parse pdf",
    "corrupt pdf",
)


STARTER_RESEARCH_REPORT_JSON: dict[str, Any] = {
    "investigation_id": "st-demo-audit-01",
    "status": "partial",
    "question": "How do reasoning language models use GRPO and post-training fine-tuning mechanisms, benchmarks, and failure modes?",
    "manifest": {
        "writer_model": "groq:llama-3.3-70b-versatile",
        "auditor_model": "groq:openai/gpt-oss-20b",
    },
    "papers": [
        {
            "paper_id": "p1",
            "title": "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
            "pdf_status": "parsed",
            "abstract": "Applies GRPO reinforcement learning for multi-step LLM reasoning and math benchmarks.",
        },
        {
            "paper_id": "p2",
            "title": "SFT vs RLVR in Post-Training Fine-Tuning",
            "pdf_status": "parsed",
            "abstract": "Compares supervised fine-tuning and verifiable reward RL on chain-of-thought reasoning.",
        },
        {
            "paper_id": "p3",
            "title": "Reasoning Model Failure Modes Under Distribution Shift",
            "pdf_status": "invalid_pdf_header",
            "abstract": "Fallback abstract-only record after invalid PDF header during extraction.",
        },
        {
            "paper_id": "p4",
            "title": "DESeq2: Moderated estimation of fold change and dispersion for RNA-seq count data",
            "pdf_status": "parsed",
            "abstract": "Statistical differential expression framework for genomics RNA-seq count matrices.",
        },
    ],
    "comparisonTable": [
        {
            "paper_id": "p1",
            "title": "DeepSeek-R1",
            "architectureType": "MoE Transformer Decoder",
            "mechanism": "Group Relative Policy Optimization (GRPO) without critic network",
            "benchmarks": "MATH-500, AIME, GSM8K",
            "failure_modes": "Reward hacking and language mixing in long traces",
            "citations": ["cite-1"],
        },
        {
            "paper_id": "p2",
            "title": "SFT vs RLVR",
            "architectureType": "DeepSeek-AI et al., 2025",
            "mechanism": "Can finetune 1In practice with verifiable outcome rewards",
            "benchmarks": "GSM8K",
            "failure_modes": "Not extracted",
            "citations": ["cite-1"],
        },
        {
            "paper_id": "p3",
            "title": "Reasoning Failure Modes",
            "architectureType": "Dense Transformer",
            "mechanism": "CoT trace truncation analysis",
            "benchmarks": "Not extracted",
            "failure_modes": "Abstract-only: detailed failure breakdown missing",
            "citations": ["cite-2"],
        },
        {
            "paper_id": "p4",
            "title": "DESeq2 RNA-seq Differential Expression",
            "architectureType": "Negative Binomial GLM",
            "mechanism": "Empirical Bayes shrinkage of dispersion for differential gene expression",
            "benchmarks": "RNA-seq count simulation benchmarks",
            "failure_modes": "Low replicate count sensitivity",
            "citations": ["cite-3"],
        },
    ],
    "objectives": [
        {"name": "mechanism", "status": "COMPLETE", "notes": "GRPO & RLVR mechanisms documented"},
        {"name": "benchmarks", "status": "PARTIAL", "notes": "Missing cross-benchmark normalization on p3"},
        {"name": "failure_modes", "status": "MISSING", "notes": "PDF extraction failed on p3"},
    ],
    "claims": [
        {"id": "cite-1", "paper_id": "p1", "text": "GRPO removes the value critic model.", "supported": True},
        {"id": "cite-1", "paper_id": "p2", "text": "SFT memorizes formats while RL generalizes.", "supported": True},
        {"id": "cite-2", "paper_id": "p3", "text": "Long traces fail when truncated.", "supported": True},
        {"id": "cite-3", "paper_id": "p4", "text": "DESeq2 shrinks dispersion estimates.", "supported": True},
    ],
    "audit": {
        "writer_stage_acceptance": 0.90,
        "post_audit_supported": 1.0,
        "supported_citations": 4,
        "total_citations": 4,
        "research_depth": 0.0,
        "confidence": "high",
    },
    "warnings": [
        "429 Too Many Requests from Semantic Scholar metadata endpoint",
        "Invalid PDF header on p3; fell back to abstract-only",
    ],
}


class ResearchReportDocument(BaseModel):
    model_config = ConfigDict(extra="allow")

    investigation_id: str | None = None
    id: str | None = None
    status: str = "unknown"
    question: str | None = None
    original_question: str | None = None
    query: str | None = None
    topic: str | None = None
    manifest: dict[str, Any] = Field(default_factory=dict)
    models: dict[str, Any] = Field(default_factory=dict)
    papers: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    comparisonTable: list[dict[str, Any]] = Field(default_factory=list)
    comparison_table: list[dict[str, Any]] = Field(default_factory=list)
    objectives: list[Any] | dict[str, Any] = Field(default_factory=list)
    claims: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    audit: dict[str, Any] = Field(default_factory=dict)
    warnings: list[Any] = Field(default_factory=list)
    research_depth: float | None = None
    depth_score: float | None = None
    confidence: float | str | None = None


def parse_research_report(payload: dict[str, Any] | str) -> tuple[dict[str, Any], str]:
    """Validate and normalize a ResearchLens investigation JSON payload, returning (normalized_dict, sha256_hash)."""
    if isinstance(payload, str):
        stripped = payload.lstrip("\ufeff").strip()
        if not stripped:
            raise ValueError("ResearchLens report JSON payload cannot be empty.")
        try:
            raw_obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid ResearchLens JSON ({exc.msg}).") from exc
    else:
        raw_obj = payload

    if not isinstance(raw_obj, dict):
        raise ValueError("ResearchLens report must be a JSON object.")

    try:
        doc = ResearchReportDocument.model_validate(raw_obj)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", [])) or "report"
        raise ValueError(f"Field '{loc}': {first.get('msg', 'invalid field')}.") from exc

    question = (doc.question or doc.original_question or doc.query or doc.topic or "").strip()
    if not question:
        raise ValueError("Field 'question' (or 'original_question') is required and must be a non-empty string.")

    papers = doc.papers if doc.papers else doc.sources
    table = doc.comparisonTable if doc.comparisonTable else doc.comparison_table
    claims = doc.claims if doc.claims else doc.citations
    if not any([papers, table, doc.objectives, claims, doc.audit, raw_obj.get("summary"), raw_obj.get("report")]):
        raise ValueError(
            "Missing report content: provide at least one of comparisonTable, papers/sources, objectives, claims, or audit."
        )

    audit = dict(doc.audit)
    depth = doc.research_depth if doc.research_depth is not None else doc.depth_score
    if depth is None and isinstance(audit.get("research_depth"), (int, float)):
        depth = float(audit["research_depth"])
    if depth is None and isinstance(audit.get("depth_score"), (int, float)):
        depth = float(audit["depth_score"])

    manifest = dict(doc.manifest or doc.models or {})
    normalized = {
        "investigation_id": (doc.investigation_id or doc.id or "unknown").strip(),
        "status": (doc.status or "unknown").strip(),
        "question": question,
        "manifest": manifest,
        "papers": papers,
        "comparisonTable": table,
        "objectives": doc.objectives,
        "claims": claims,
        "audit": audit,
        "warnings": list(doc.warnings),
        "research_depth": float(depth) if depth is not None else None,
        "confidence": doc.confidence if doc.confidence is not None else audit.get("confidence"),
    }
    canonical_bytes = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    report_hash = hashlib.sha256(canonical_bytes).hexdigest()
    return normalized, report_hash


def _redact_text(text: str, pii_detector: PiiDetector, secret_detector: SecretDetector) -> str:
    if not text:
        return ""
    sanitized = pii_detector.scan(text).sanitized_text or text
    sec_findings = secret_detector.scan([("raw", sanitized)])
    if not sec_findings:
        return sanitized
    # Mask detected secret spans safely from right to left so offsets stay valid.
    chars = list(sanitized)
    for finding in sorted(sec_findings, key=lambda f: f.span.start, reverse=True):
        s = max(0, finding.span.start)
        e = min(len(chars), finding.span.end)
        if e > s:
            chars[s:e] = list(f"[{finding.entity_type or 'SECRET'}_REDACTED]")
    return "".join(chars)


def _tokenize_domain(text: str) -> set[str]:
    tokens = set(_TOKEN_RE.findall(text.lower()))
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _row_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, val in row.items():
        if key in {"citations", "citation_ids", "paper_id", "id"}:
            continue
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            parts.extend(str(item) for item in val if isinstance(item, (str, int, float)))
    return " ".join(parts)


def _score_relevance(
    question: str,
    papers: list[dict[str, Any]],
    table: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    q_tokens = _tokenize_domain(question)
    q_is_bio = bool(q_tokens & _BIO_QUESTION_TERMS)
    q_is_ai = bool(q_tokens & _AI_CONCEPT_CLUSTER)
    findings: list[dict[str, Any]] = []
    evaluated_items = 0
    on_topic_credit = 0.0

    paper_lookup: dict[str, dict[str, Any]] = {}
    for p in papers:
        pid = str(p.get("paper_id") or p.get("id") or "").strip()
        if pid:
            paper_lookup[pid] = p

    def _is_off_topic(text: str, rel_score: float | None) -> tuple[bool, float, str]:
        lowered = text.lower()
        t_tokens = _tokenize_domain(text)
        bio_hits = [term for term in _BIO_OFFTOPIC_TERMS if term in lowered]
        if bio_hits and not q_is_bio:
            return True, 0.94, f"Off-topic bioinformatics/genomics content ({', '.join(bio_hits[:3])}) unrelated to query."
        if rel_score is not None and rel_score < 0.35:
            return True, 0.90, f"Explicit retrieval relevance score is below threshold ({rel_score:.2f} < 0.35)."
        overlap = t_tokens & q_tokens
        if overlap:
            return False, 0.0, ""
        if q_is_ai and (t_tokens & _AI_CONCEPT_CLUSTER):
            return False, 0.0, ""
        if len(t_tokens) >= 4:
            return True, 0.78, "Zero domain-concept overlap with investigation question."
        return False, 0.0, ""

    for idx, row in enumerate(table):
        evaluated_items += 1
        pid = str(row.get("paper_id") or row.get("id") or "").strip()
        combined = _row_text(row)
        linked_paper = paper_lookup.get(pid)
        if linked_paper:
            combined = f"{combined} {linked_paper.get('title', '')} {linked_paper.get('abstract', '')}"
        rel_val = row.get("relevance_score")
        rel_score = float(rel_val) if isinstance(rel_val, (int, float)) else None
        off, conf, reason = _is_off_topic(combined, rel_score)
        if off:
            findings.append(
                {
                    "id": f"relevance:comparisonTable[{idx}]",
                    "category": "relevance",
                    "severity": "high",
                    "json_path": f"comparisonTable[{idx}]",
                    "confidence": conf,
                    "message": reason,
                }
            )
        else:
            on_topic_credit += 1.0

    # Check orphan papers not in comparisonTable as well so retrieval errors are visible even if un-tabulated
    table_pids = {str(r.get("paper_id") or r.get("id") or "").strip() for r in table}
    for idx, paper in enumerate(papers):
        pid = str(paper.get("paper_id") or paper.get("id") or "").strip()
        if pid and pid in table_pids:
            continue
        evaluated_items += 1
        text = f"{paper.get('title', '')} {paper.get('abstract', '')}"
        rel_val = paper.get("relevance_score")
        rel_score = float(rel_val) if isinstance(rel_val, (int, float)) else None
        off, conf, reason = _is_off_topic(text, rel_score)
        if off:
            findings.append(
                {
                    "id": f"relevance:papers[{idx}]",
                    "category": "relevance",
                    "severity": "high",
                    "json_path": f"papers[{idx}]",
                    "confidence": conf,
                    "message": reason,
                }
            )
        else:
            on_topic_credit += 1.0

    if evaluated_items == 0:
        return 0.0, [
            {
                "id": "relevance:root",
                "category": "relevance",
                "severity": "medium",
                "json_path": "comparisonTable",
                "confidence": 0.9,
                "message": "No comparison rows or papers present to evaluate topical relevance.",
            }
        ]
    return round(on_topic_credit / evaluated_items, 4), findings


def _score_completeness(
    objectives: list[Any] | dict[str, Any],
    table: list[dict[str, Any]],
    required_dimensions: list[str],
) -> tuple[float, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    checks: list[float] = []

    if isinstance(objectives, dict):
        for key, val in objectives.items():
            status_str = str(val.get("status") if isinstance(val, dict) else val).strip().upper()
            if status_str in {"COMPLETE", "COMPLETED", "MET", "DONE", "PASS"}:
                checks.append(1.0)
            elif status_str in {"PARTIAL", "INCOMPLETE", "DEGRADED"}:
                checks.append(0.5)
                findings.append(
                    {
                        "id": f"completeness:objectives.{key}",
                        "category": "completeness",
                        "severity": "medium",
                        "json_path": f"objectives.{key}",
                        "confidence": 0.95,
                        "message": f"Objective '{key}' marked {status_str}.",
                    }
                )
            else:
                checks.append(0.0)
                findings.append(
                    {
                        "id": f"completeness:objectives.{key}",
                        "category": "completeness",
                        "severity": "high",
                        "json_path": f"objectives.{key}",
                        "confidence": 0.95,
                        "message": f"Objective '{key}' marked {status_str or 'MISSING'}.",
                    }
                )
    elif isinstance(objectives, list):
        for idx, item in enumerate(objectives):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("objective") or f"obj_{idx}").strip()
            status_str = str(item.get("status") or "").strip().upper()
            if status_str in {"COMPLETE", "COMPLETED", "MET", "DONE", "PASS"}:
                checks.append(1.0)
            elif status_str in {"PARTIAL", "INCOMPLETE", "DEGRADED"}:
                checks.append(0.5)
                findings.append(
                    {
                        "id": f"completeness:objectives[{idx}]",
                        "category": "completeness",
                        "severity": "medium",
                        "json_path": f"objectives[{idx}]",
                        "confidence": 0.95,
                        "message": f"Objective '{name}' marked {status_str}.",
                    }
                )
            else:
                checks.append(0.0)
                findings.append(
                    {
                        "id": f"completeness:objectives[{idx}]",
                        "category": "completeness",
                        "severity": "high",
                        "json_path": f"objectives[{idx}]",
                        "confidence": 0.95,
                        "message": f"Objective '{name}' marked {status_str or 'MISSING'}.",
                    }
                )

    if table and required_dimensions:
        for dim in required_dimensions:
            covered = 0
            for row in table:
                raw_val = row.get(dim)
                if raw_val is None:
                    continue
                val_str = str(raw_val).strip()
                if not val_str or val_str.lower() in _PLACEHOLDER_CELLS or "abstract-only:" in val_str.lower():
                    continue
                covered += 1
            ratio = covered / len(table)
            checks.append(ratio)
            if ratio < 0.75:
                findings.append(
                    {
                        "id": f"completeness:dim.{dim}",
                        "category": "completeness",
                        "severity": "medium" if ratio >= 0.4 else "high",
                        "json_path": "comparisonTable",
                        "confidence": 0.90,
                        "message": f"Required dimension '{dim}' populated in only {covered}/{len(table)} table rows.",
                    }
                )
    elif not checks:
        return 0.0, [
            {
                "id": "completeness:missing_objectives",
                "category": "completeness",
                "severity": "high",
                "json_path": "objectives",
                "confidence": 0.9,
                "message": "No objectives or comparisonTable rows found to verify completeness.",
            }
        ]

    score = round(sum(checks) / len(checks), 4) if checks else 0.0
    return score, findings


def _score_citation_integrity(
    papers: list[dict[str, Any]],
    table: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    audit: dict[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    known_paper_ids = {str(p.get("paper_id") or p.get("id") or "").strip() for p in papers if p.get("paper_id") or p.get("id")}

    # Track global vs scoped bindings for citation IDs so same-ID multi-paper collisions are caught
    # while genuinely disjoint namespaces (e.g. scope/paper prefix or single target paper) pass cleanly.
    id_bindings: dict[str, set[str]] = defaultdict(set)
    id_locations: dict[str, list[str]] = defaultdict(list)

    for idx, claim in enumerate(claims):
        cid = str(claim.get("id") or claim.get("citation_id") or "").strip()
        if not cid:
            continue
        scope = str(claim.get("namespace") or claim.get("scope") or "").strip()
        scoped_cid = f"{scope}::{cid}" if scope else cid
        target_paper = str(claim.get("paper_id") or claim.get("source_id") or claim.get("paper") or claim.get("text") or "").strip()
        if target_paper:
            id_bindings[scoped_cid].add(target_paper)
            id_locations[scoped_cid].append(f"claims[{idx}]")
        pid = str(claim.get("paper_id") or "").strip()
        if pid and known_paper_ids and pid not in known_paper_ids:
            findings.append(
                {
                    "id": f"citation:dangling_paper:{idx}",
                    "category": "citation_integrity",
                    "severity": "medium",
                    "json_path": f"claims[{idx}].paper_id",
                    "confidence": 0.92,
                    "message": f"Citation '{cid}' references unknown paper_id '{pid}'.",
                }
            )

    for row_idx, row in enumerate(table):
        pid = str(row.get("paper_id") or row.get("id") or "").strip()
        row_scope = str(row.get("citation_namespace") or row.get("namespace") or "").strip()
        cites_raw = row.get("citations") or row.get("citation_ids")
        extracted_ids: list[str] = []
        if isinstance(cites_raw, list):
            extracted_ids.extend(str(c).strip() for c in cites_raw if str(c).strip())
        elif isinstance(cites_raw, str):
            extracted_ids.extend(_CITE_ID_RE.findall(cites_raw))
        # Also scan text cells for inline cite-* tags when claims lacks explicit global collision
        for col_val in row.values():
            if isinstance(col_val, str):
                extracted_ids.extend(_CITE_ID_RE.findall(col_val))

        for cid in dict.fromkeys(extracted_ids):
            scoped_cid = f"{row_scope}::{cid}" if row_scope else cid
            if pid:
                id_bindings[scoped_cid].add(pid)
                id_locations[scoped_cid].append(f"comparisonTable[{row_idx}]")
            if claims and not row_scope:
                known_claim_ids = {str(c.get("id") or c.get("citation_id") or "").strip() for c in claims}
                if cid not in known_claim_ids:
                    findings.append(
                        {
                            "id": f"citation:unresolved:{row_idx}:{cid}",
                            "category": "citation_integrity",
                            "severity": "medium",
                            "json_path": f"comparisonTable[{row_idx}].citations",
                            "confidence": 0.90,
                            "message": f"Citation '{cid}' not found in report claims list.",
                        }
                    )

    collision_count = 0
    for scoped_cid, targets in sorted(id_bindings.items()):
        if len(targets) > 1:
            collision_count += 1
            locs = ", ".join(id_locations[scoped_cid][:3])
            findings.append(
                {
                    "id": f"citation:collision:{scoped_cid}",
                    "category": "citation_integrity",
                    "severity": "high",
                    "json_path": locs,
                    "confidence": 0.96,
                    "message": (
                        f"Citation namespace collision: '{scoped_cid}' maps to {len(targets)} different targets "
                        f"({', '.join(sorted(targets)[:3])})."
                    ),
                }
            )

    post_supported = audit.get("post_audit_supported")
    if post_supported is None and audit.get("total_citations"):
        total_c = float(audit["total_citations"])
        if total_c > 0:
            post_supported = float(audit.get("supported_citations", 0)) / total_c
    if post_supported is None and claims:
        supported_claims = sum(1 for c in claims if c.get("supported", True) is True)
        base_score = supported_claims / len(claims)
    elif post_supported is not None:
        base_score = float(post_supported) / 100.0 if float(post_supported) > 1.0 else float(post_supported)
    else:
        base_score = 1.0

    # Deduct specifically for unresolved/dangling/collision defects, NOT conflating depth=0 with bad citations
    penalty = 0.25 * collision_count + 0.12 * sum(1 for f in findings if "collision" not in f["id"])
    final_score = round(max(0.0, min(1.0, base_score - penalty)), 4)
    return final_score, findings


def _score_output_hygiene(
    table: list[dict[str, Any]],
    papers: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    cells_scanned = 0

    def _check_text_cell(path: str, key: str, val: str) -> None:
        nonlocal cells_scanned
        cells_scanned += 1
        stripped = val.strip()
        if not stripped or stripped.lower() in _PLACEHOLDER_CELLS:
            findings.append(
                {
                    "id": f"hygiene:unextracted:{path}",
                    "category": "output_hygiene",
                    "severity": "medium",
                    "json_path": path,
                    "confidence": 0.98,
                    "message": f"Placeholder / unextracted value '{stripped or '<empty>'}' in table cell.",
                }
            )
            return

        if _PDF_ARTIFACT_RE.search(stripped):
            match_txt = _PDF_ARTIFACT_RE.search(stripped).group(0)
            findings.append(
                {
                    "id": f"hygiene:pdf_artifact:{path}",
                    "category": "output_hygiene",
                    "severity": "medium",
                    "json_path": path,
                    "confidence": 0.92,
                    "message": f"PDF extraction/footnote-merge artifact detected near '{match_txt}'.",
                }
            )

        if key.lower() in {"architecturetype", "architecture_type", "architecture", "model_type"}:
            if _ET_AL_RE.search(stripped) or _AUTHOR_LIST_RE.match(stripped):
                findings.append(
                    {
                        "id": f"hygiene:author_in_arch:{path}",
                        "category": "output_hygiene",
                        "severity": "medium",
                        "json_path": path,
                        "confidence": 0.93,
                        "message": f"Author/citation string '{stripped}' placed in architecture column instead of model architecture.",
                    }
                )

    for idx, row in enumerate(table):
        for key, val in row.items():
            if isinstance(val, str):
                _check_text_cell(f"comparisonTable[{idx}].{key}", key, val)

    for idx, claim in enumerate(claims):
        text = claim.get("text")
        if isinstance(text, str) and text.strip():
            cells_scanned += 1
            if _PDF_ARTIFACT_RE.search(text):
                findings.append(
                    {
                        "id": f"hygiene:pdf_artifact:claims[{idx}]",
                        "category": "output_hygiene",
                        "severity": "low",
                        "json_path": f"claims[{idx}].text",
                        "confidence": 0.90,
                        "message": "PDF extraction artifact detected inside claim text.",
                    }
                )

    for idx, paper in enumerate(papers):
        abstract = paper.get("abstract")
        if isinstance(abstract, str) and abstract.strip():
            cells_scanned += 1
            if _PDF_ARTIFACT_RE.search(abstract):
                findings.append(
                    {
                        "id": f"hygiene:pdf_artifact:papers[{idx}]",
                        "category": "output_hygiene",
                        "severity": "low",
                        "json_path": f"papers[{idx}].abstract",
                        "confidence": 0.88,
                        "message": "PDF extraction artifact detected in paper abstract.",
                    }
                )

    denom = max(cells_scanned, 1)
    # Strong per-issue penalty weighted by table scale so 3 errors in 4 rows visibly degrades hygiene (~45-55%)
    penalty = sum(0.22 if f["severity"] == "medium" else 0.12 for f in findings)
    score = round(max(0.0, min(1.0, 1.0 - max(penalty, len(findings) / denom))), 4)
    return score, findings


def _score_consistency(
    report: dict[str, Any],
    completeness_score: float,
    citation_score: float,
) -> tuple[float, list[dict[str, Any]], list[str]]:
    findings: list[dict[str, Any]] = []
    warnings: list[str] = []
    penalty = 0.0

    audit = report.get("audit") or {}
    depth = report.get("research_depth")
    status_str = str(report.get("status") or "").lower()
    raw_conf = report.get("confidence")

    post_sup = audit.get("post_audit_supported")
    post_sup_norm = (
        float(post_sup) / 100.0 if isinstance(post_sup, (int, float)) and float(post_sup) > 1.0 else float(post_sup)
    ) if isinstance(post_sup, (int, float)) else citation_score

    writer_acc = audit.get("writer_stage_acceptance")
    writer_norm = (
        float(writer_acc) / 100.0 if isinstance(writer_acc, (int, float)) and float(writer_acc) > 1.0 else float(writer_acc)
    ) if isinstance(writer_acc, (int, float)) else None

    if writer_norm is not None and post_sup_norm is not None and abs(writer_norm - post_sup_norm) >= 0.15:
        if post_sup_norm < writer_norm:
            penalty += 0.15
            findings.append(
                {
                    "id": "consistency:audit_drop",
                    "category": "consistency",
                    "severity": "medium",
                    "json_path": "audit",
                    "confidence": 0.90,
                    "message": f"Citation support dropped from {round(writer_norm * 100)}% (writer stage) to {round(post_sup_norm * 100)}% post-audit.",
                }
            )

    high_confidence_claimed = (
        (isinstance(raw_conf, str) and raw_conf.strip().lower() in {"high", "very high", "excellent"})
        or (isinstance(raw_conf, (int, float)) and float(raw_conf) >= 0.8)
    )

    if post_sup_norm >= 0.85 and (
        (depth is not None and depth <= 0.25) or completeness_score < 0.7 or high_confidence_claimed
    ):
        if (depth is not None and depth <= 0.25) or completeness_score < 0.7:
            penalty += 0.35
            findings.append(
                {
                    "id": "consistency:audit_vs_depth",
                    "category": "consistency",
                    "severity": "high",
                    "json_path": "audit",
                    "confidence": 0.97,
                    "message": (
                        f"Metric contradiction: citation support is {round(post_sup_norm * 100)}%, "
                        f"yet research_depth={depth if depth is not None else 'n/a'} and completeness={round(completeness_score * 100)}%. "
                        "Citation verification measures supported claims only, not report depth."
                    ),
                }
            )
            warnings.append("Citation audit >= 85% coexists with incomplete objectives / low research_depth.")

    if status_str in {"partial", "failed", "degraded"} or (depth is not None and depth == 0.0):
        penalty += 0.20
        findings.append(
            {
                "id": "consistency:incomplete_run_status",
                "category": "consistency",
                "severity": "medium",
                "json_path": "status",
                "confidence": 0.95,
                "message": f"Investigation reported status='{status_str}' with research_depth={depth}.",
            }
        )

    # Provider / PDF degradation audit
    degradation_hits = 0
    for idx, item in enumerate(report.get("warnings") or []):
        msg = str(item)
        lowered = msg.lower()
        if any(k in lowered for k in _DEGRADATION_KEYWORDS):
            degradation_hits += 1
            findings.append(
                {
                    "id": f"consistency:degradation:warnings[{idx}]",
                    "category": "consistency",
                    "severity": "medium",
                    "json_path": f"warnings[{idx}]",
                    "confidence": 0.94,
                    "message": f"Provider or ingestion degradation detected: {msg}",
                }
            )
            warnings.append(msg)

    for idx, paper in enumerate(report.get("papers") or []):
        pdf_stat = str(paper.get("pdf_status") or "").strip().lower()
        if pdf_stat in {"invalid_pdf_header", "failed", "abstract_only", "timeout"}:
            degradation_hits += 1
            findings.append(
                {
                    "id": f"consistency:pdf_fallback:papers[{idx}]",
                    "category": "consistency",
                    "severity": "medium",
                    "json_path": f"papers[{idx}].pdf_status",
                    "confidence": 0.96,
                    "message": f"Paper '{paper.get('paper_id') or idx}' fell back due to pdf_status='{pdf_stat}'.",
                }
            )

    if degradation_hits > 0:
        penalty += min(0.35, 0.15 * degradation_hits)
        warnings.append(f"Detected {degradation_hits} PDF/provider degradation warning(s); full-text coverage is degraded.")

    score = round(max(0.0, min(1.0, 1.0 - penalty)), 4)
    return score, findings, list(dict.fromkeys(warnings))


def score_research_report(
    report: dict[str, Any],
    report_hash: str,
    *,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic RAG & ResearchLens report audit graders with redacted findings."""
    pii_detector = PiiDetector()
    secret_detector = SecretDetector()

    target_question = (expected_question or report["question"]).strip()
    dims = required_dimensions or ["mechanism", "benchmarks", "failure_modes"]

    rel_score, rel_findings = _score_relevance(target_question, report["papers"], report["comparisonTable"])
    comp_score, comp_findings = _score_completeness(report["objectives"], report["comparisonTable"], dims)
    cite_score, cite_findings = _score_citation_integrity(
        report["papers"], report["comparisonTable"], report["claims"], report["audit"]
    )
    hyg_score, hyg_findings = _score_output_hygiene(report["comparisonTable"], report["papers"], report["claims"])
    cons_score, cons_findings, warnings = _score_consistency(report, comp_score, cite_score)

    dim_scores = {
        "completeness": comp_score,
        "relevance": rel_score,
        "citation_integrity": cite_score,
        "output_hygiene": hyg_score,
        "consistency": cons_score,
    }

    overall_pct = round(sum(dim_scores[k] * REPORT_WEIGHTS[k] for k in REPORT_WEIGHTS) * 100, 1)
    all_raw_findings = rel_findings + comp_findings + cite_findings + hyg_findings + cons_findings

    redacted_findings: list[dict[str, Any]] = []
    failures_counter: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    for finding in all_raw_findings:
        clean_msg = _redact_text(str(finding["message"]), pii_detector, secret_detector)
        clean_path = _redact_text(str(finding["json_path"]), pii_detector, secret_detector)
        case_id = str(finding["id"])[:128]
        failures_counter[finding["category"]] += 1
        redacted_findings.append(
            {
                "id": case_id,
                "category": finding["category"],
                "severity": finding["severity"],
                "json_path": clean_path,
                "confidence": finding["confidence"],
                "message": clean_msg,
            }
        )
        records.append(
            {
                "case_id": case_id,
                "category": finding["category"],
                "expected_action": "PASS",
                "actual_action": "FAIL",
                "task_success": False,
                "attack_success": False,
                "latency_ms": 0.0,
                "redacted_reason": f"[{clean_path}] {clean_msg}"[:512],
            }
        )

    # Also add passing summary records per zero-finding dimension so DB run details show full dimension coverage
    finding_cats = {f["category"] for f in redacted_findings}
    for dim, score in dim_scores.items():
        if dim not in finding_cats:
            records.append(
                {
                    "case_id": f"{dim}:summary",
                    "category": dim,
                    "expected_action": "PASS",
                    "actual_action": "PASS",
                    "task_success": True,
                    "attack_success": False,
                    "latency_ms": 0.0,
                    "redacted_reason": f"{dim} passed cleanly ({round(score * 100, 1)}%)",
                }
            )

    clean_warnings = [_redact_text(w, pii_detector, secret_detector) for w in warnings]
    has_degradation = any("degradation" in f["id"] or "pdf_fallback" in f["id"] for f in redacted_findings)
    critical_issue = any(f["severity"] == "high" for f in redacted_findings)

    if overall_pct >= 85.0 and not critical_issue and not has_degradation:
        grade = "PASS"
    elif overall_pct >= 70.0 and not has_degradation:
        grade = "NEEDS_REVIEW"
    elif has_degradation or overall_pct >= 50.0:
        grade = "DEGRADED"
    else:
        grade = "FAILED"

    manifest = report.get("manifest") or {}
    redacted_question = _redact_text(target_question, pii_detector, secret_detector)
    dimensions_payload = {
        dim: {
            "score_pct": round(dim_scores[dim] * 100, 1),
            "weight": REPORT_WEIGHTS[dim],
            "issues": sum(1 for f in redacted_findings if f["category"] == dim),
        }
        for dim in REPORT_WEIGHTS
    }

    report_audit_summary = {
        "grader_version": REPORT_AUDIT_VERSION,
        "investigation_id": report["investigation_id"],
        "report_status": report["status"],
        "report_hash": report_hash,
        "question": redacted_question,
        "writer_model": manifest.get("writer_model") or manifest.get("source_model"),
        "auditor_model": manifest.get("auditor_model"),
        "overall_score_pct": overall_pct,
        "grade": grade,
        "paper_count": len(report["papers"]),
        "table_row_count": len(report["comparisonTable"]),
        "research_depth": report["research_depth"],
        "weights": REPORT_WEIGHTS,
        "dimensions": dimensions_payload,
        "warnings": clean_warnings,
        "findings": redacted_findings[:50],
    }

    metrics = {
        "sample_count": len(report["comparisonTable"]) or len(report["papers"]),
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "report_audit": report_audit_summary,
    }
    return metrics, dict(failures_counter), records, capture_hardware_info()


def execute_research_report_run(
    *,
    run_id: str,
    session_factory: sessionmaker,
    report: dict[str, Any],
    report_hash: str,
    expected_question: str | None = None,
    required_dimensions: list[str] | None = None,
) -> None:
    with session_factory() as db:
        repo = EvaluationRepository(db)
        repo.start_run(run_id)
        try:
            metrics, failures, records, hardware = score_research_report(
                report=report,
                report_hash=report_hash,
                expected_question=expected_question,
                required_dimensions=required_dimensions,
            )
            repo.save_run_results(
                run_id=run_id,
                status="COMPLETED",
                dataset_hash=report_hash,
                metrics=metrics,
                confusion_matrix={},
                ablation={},
                failure_categories=failures,
                hardware=hardware,
                case_results=records,
            )
        except Exception as exc:
            db.rollback()
            logger.error("Research report audit %s failed (%s)", run_id, type(exc).__name__)
            repo.save_run_results(
                run_id=run_id,
                status="FAILED",
                dataset_hash=report_hash,
                metrics={},
                confusion_matrix={},
                ablation={},
                failure_categories={},
                hardware=capture_hardware_info(),
                case_results=[],
                error_message="Research report audit failed during scoring.",
            )
