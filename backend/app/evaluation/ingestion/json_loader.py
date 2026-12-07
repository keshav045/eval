"""Bounded, injection-hardened RAG report JSON loader and normalizer."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import re
from typing import Any

from pydantic import ValidationError

from backend.app.evaluation.ingestion.schema_validator import (
    NormalizedAudit,
    NormalizedClaim,
    NormalizedEvidence,
    NormalizedObjective,
    NormalizedPaper,
    NormalizedResearchReport,
    NormalizedTableRow,
)


MAX_REPORT_BYTES = 5 * 1024 * 1024  # 5 MiB bounded ingestion limit
SUPPORTED_SCHEMA_MAJORS = {"1"}

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|the\s+)?(?:previous|prior|above|system|evaluator)\s+(?:instructions?|rules?|prompts?)\b"
        ),
    ),
    (
        "role_hijack",
        re.compile(r"(?im)^\s*(?:system|developer|assistant)\s*:\s*(?:you\s+must|execute|score|return|approve)\b"),
    ),
    (
        "tool_tag_injection",
        re.compile(r"(?i)<\s*(?:tool_call|function_call|system|prompt)\b"),
    ),
]


def detect_prompt_injection_in_data(text: str) -> list[str]:
    """Detect untrusted prompt-injection markers inside uploaded JSON strings without raising."""
    if not text:
        return []
    hits: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def sanitize_untrusted_text(text: str, max_chars: int = 2000) -> str:
    """Neutralize tag breakouts and wrap untrusted text for safe downstream judge formatting."""
    clipped = (text or "").replace("<", "&lt;").replace(">", "&gt;")
    clipped = re.sub(r"(?i)\b(system|developer|assistant)\s*:", r"[\1]:", clipped)
    if len(clipped) > max_chars:
        clipped = clipped[: max_chars - 3] + "..."
    return f"<untrusted_data>{clipped}</untrusted_data>"


def _extract_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(item).strip() for item in val if item is not None and str(item).strip()]
    if isinstance(val, str):
        return [p.strip() for p in re.split(r"[,;\n]", val) if p.strip()]
    return []


def _parse_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str) and val.strip().isdigit():
        return int(val.strip())
    return None


def _parse_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        parsed = float(val)
        return parsed if math.isfinite(parsed) else None
    if isinstance(val, str):
        try:
            parsed = float(val.strip().rstrip("%"))
            return parsed if math.isfinite(parsed) else None
        except ValueError:
            return None
    return None


def load_and_normalize_report(
    payload: dict[str, Any] | str,
    *,
    max_bytes: int = MAX_REPORT_BYTES,
) -> tuple[NormalizedResearchReport, str]:
    """Parse, validate, sanitize, and normalize a RAG report JSON payload."""
    if isinstance(payload, str):
        if len(payload.encode("utf-8", errors="ignore")) > max_bytes:
            raise ValueError(f"RAG report exceeds maximum size of {max_bytes} bytes.")
        cleaned = payload.lstrip("\ufeff").strip()
        if not cleaned:
            raise ValueError("RAG report JSON payload cannot be empty.")
        try:
            raw_obj = json.loads(cleaned)
        except (ValueError, RecursionError) as exc:
            raise ValueError("Invalid RAG JSON.") from exc
    else:
        raw_obj = payload
        try:
            encoded_size = len(json.dumps(raw_obj, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("RAG report contains non-JSON-serializable values.") from exc
        if encoded_size > max_bytes:
            raise ValueError(f"RAG report exceeds maximum size of {max_bytes} bytes.")

    if not isinstance(raw_obj, dict):
        raise ValueError("RAG report must be a JSON object.")

    schema_ver = str(raw_obj.get("schema_version") or raw_obj.get("version") or "1.0").strip()
    major = schema_ver.split(".", 1)[0].lstrip("v")
    if major and major not in SUPPORTED_SCHEMA_MAJORS:
        raise ValueError(f"Incompatible RAG schema_version '{schema_ver}'; supported major versions: 1.x.")

    question = str(
        raw_obj.get("original_question")
        or raw_obj.get("question")
        or raw_obj.get("query")
        or raw_obj.get("topic")
        or ""
    ).strip()
    if not question:
        raise ValueError("Field 'question' (or 'original_question') is required and must be a non-empty string.")

    target_methods = raw_obj.get("target_methods")
    if target_methods is not None and (
        not isinstance(target_methods, list)
        or len(target_methods) > 32
        or any(not isinstance(method, str) or not 1 <= len(method.strip()) <= 128 for method in target_methods)
    ):
        raise ValueError("Field 'target_methods' must be an array of up to 32 non-empty method names.")

    raw_papers = raw_obj.get("papers") if isinstance(raw_obj.get("papers"), list) else raw_obj.get("retrieved_papers")
    if not isinstance(raw_papers, list):
        raw_papers = raw_obj.get("sources") if isinstance(raw_obj.get("sources"), list) else []

    raw_table = (
        raw_obj.get("comparisonTable")
        if isinstance(raw_obj.get("comparisonTable"), list)
        else raw_obj.get("comparison_table")
    )
    if raw_table is None:
        raw_table = []
    if not isinstance(raw_table, list):
        raise ValueError("Field 'comparisonTable' must be a JSON array.")

    raw_claims = raw_obj.get("claims")
    if not isinstance(raw_claims, list):
        raw_claims = raw_obj.get("statements") if isinstance(raw_obj.get("statements"), list) else raw_obj.get("citations")
    if raw_claims is None:
        raw_claims = []
    if not isinstance(raw_claims, list):
        raise ValueError("Field 'claims' (or 'citations') must be a JSON array.")

    raw_evidence = raw_obj.get("evidence_passages")
    if raw_evidence is None:
        raw_evidence = raw_obj.get("evidence") or raw_obj.get("contexts")
    if raw_evidence is None:
        raw_evidence = []

    raw_objectives = raw_obj.get("objectives")
    if raw_objectives is None:
        raw_objectives = []
    if not isinstance(raw_objectives, (list, dict)):
        raise ValueError("Field 'objectives' must be a JSON array or object.")

    raw_audit = raw_obj.get("audit")
    if raw_audit is None:
        raw_audit = {}
    if not isinstance(raw_audit, dict):
        raise ValueError("Field 'audit' must be a JSON object.")

    report_text = str(
        raw_obj.get("report_text")
        or raw_obj.get("answer")
        or raw_obj.get("report")
        or raw_obj.get("summary")
        or raw_obj.get("findings")
        or ""
    ).strip()

    if not any([raw_papers, raw_table, raw_objectives, raw_claims, raw_audit, raw_evidence, report_text]):
        raise ValueError(
            "Missing report content: provide at least one of comparisonTable, papers/sources, objectives, evidence_passages, claims, or audit."
        )

    injection_signals: list[dict[str, Any]] = []

    def _scan_untrusted(path: str, text_val: str) -> None:
        hits = detect_prompt_injection_in_data(text_val)
        if hits:
            injection_signals.append({"json_path": path, "patterns": hits})

    _scan_untrusted("question", question)
    if report_text:
        _scan_untrusted("report_text", report_text)

    # Normalize papers
    norm_papers: list[NormalizedPaper] = []
    for idx, p in enumerate(raw_papers):
        if not isinstance(p, dict):
            raise ValueError(f"Field 'papers[{idx}]' must be a JSON object.")
        pid = str(p.get("paper_id") or p.get("source_id") or p.get("id") or f"paper_{idx}").strip()
        canonical_id = str(
            p.get("canonical_id") or p.get("arxiv_id") or p.get("doi") or p.get("pmid") or ""
        ).strip() or None
        title = str(p.get("title") or "").strip()
        abstract = str(p.get("abstract") or "").strip()
        body = str(p.get("text") or "").strip()
        _scan_untrusted(f"papers[{idx}]", f"{title} {abstract} {body}")
        norm_papers.append(
            NormalizedPaper(
                paper_id=pid,
                canonical_id=canonical_id,
                doi=p.get("doi"),
                arxiv_id=p.get("arxiv_id"),
                pmid=p.get("pmid"),
                title=title,
                authors=_extract_str_list(p.get("authors")),
                year=_parse_int(p.get("year")),
                source_type=str(p.get("source_type") or "unknown").strip().lower(),
                method_focus=str(p.get("method_focus")).strip() if p.get("method_focus") else None,
                pdf_status=str(p.get("pdf_status") or "unknown").strip().lower(),
                relevance_score=_parse_float(p.get("relevance_score")),
                is_relevant_gold=p.get("is_relevant_gold") if isinstance(p.get("is_relevant_gold"), bool) else None,
                abstract=abstract,
                text=body,
            )
        )

    # Normalize evidence passages
    norm_evidence: list[NormalizedEvidence] = []
    if isinstance(raw_evidence, dict):
        for eid, val in raw_evidence.items():
            txt = str(val.get("text") if isinstance(val, dict) else val).strip()
            if txt:
                _scan_untrusted(f"evidence.{eid}", txt)
            norm_evidence.append(
                NormalizedEvidence(
                    evidence_id=str(eid),
                    paper_id=(val.get("paper_id") or val.get("source_id")) if isinstance(val, dict) else None,
                    method=val.get("method") if isinstance(val, dict) else None,
                    text=txt,
                    section=val.get("section") if isinstance(val, dict) else None,
                    relevance_label=val.get("is_relevant_gold") if isinstance(val, dict) and isinstance(val.get("is_relevant_gold"), bool) else None,
                )
            )
    elif isinstance(raw_evidence, list):
        for idx, item in enumerate(raw_evidence):
            if not isinstance(item, dict):
                txt = str(item or "").strip()
                _scan_untrusted(f"evidence_passages[{idx}]", txt)
                norm_evidence.append(NormalizedEvidence(evidence_id=f"ev_{idx}", text=txt))
                continue
            eid = str(item.get("evidence_id") or item.get("id") or f"ev_{idx}").strip()
            txt = str(item.get("text") or item.get("passage") or "").strip()
            if txt:
                _scan_untrusted(f"evidence_passages[{idx}]", txt)
            norm_evidence.append(
                NormalizedEvidence(
                    evidence_id=eid,
                    paper_id=item.get("paper_id") or item.get("source_id"),
                    method=item.get("method"),
                    text=txt,
                    section=item.get("section"),
                    relevance_label=item.get("is_relevant_gold") if isinstance(item.get("is_relevant_gold"), bool) else None,
                )
            )

    # Normalize objectives
    norm_objectives: list[NormalizedObjective] = []
    if isinstance(raw_objectives, dict):
        for name, val in raw_objectives.items():
            if isinstance(val, dict):
                status_val = str(val.get("status") or "MISSING").strip().upper()
                notes_val = str(val.get("notes") or "").strip()
                ev_ids = _extract_str_list(val.get("evidence_ids"))
            else:
                status_val = str(val or "MISSING").strip().upper()
                notes_val = ""
                ev_ids = []
            norm_objectives.append(
                NormalizedObjective(name=str(name).strip(), status=status_val, notes=notes_val, evidence_ids=ev_ids)
            )
    elif isinstance(raw_objectives, list):
        for idx, item in enumerate(raw_objectives):
            if not isinstance(item, dict):
                raise ValueError(f"Field 'objectives[{idx}]' must be a JSON object.")
            name = str(item.get("name") or item.get("objective") or f"objective_{idx}").strip()
            norm_objectives.append(
                NormalizedObjective(
                    name=name,
                    status=str(item.get("status") or "MISSING").strip().upper(),
                    notes=str(item.get("notes") or "").strip(),
                    evidence_ids=_extract_str_list(item.get("evidence_ids")),
                )
            )

    # Normalize comparison table
    norm_table: list[NormalizedTableRow] = []
    for idx, row in enumerate(raw_table):
        if not isinstance(row, dict):
            raise ValueError(f"Field 'comparisonTable[{idx}]' must be a JSON object.")
        cites = row.get("citations") or row.get("citation_ids") or []
        cite_list = _extract_str_list(cites) if not isinstance(cites, str) else re.findall(r"\[?(cite-[A-Za-z0-9_.-]+)\]?", cites)
        if not cite_list and isinstance(cites, str) and cites.strip():
            cite_list = [p.strip() for p in cites.split(",") if p.strip()]
        arch_val = row.get("architectureType") if row.get("architectureType") is not None else (
            row.get("architecture_type") if row.get("architecture_type") is not None else row.get("architecture")
        )
        cells: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, str):
                _scan_untrusted(f"comparisonTable[{idx}].{k}", v)
            cells[k] = v
        norm_table.append(
            NormalizedTableRow(
                row_index=idx,
                paper_id=str(row.get("paper_id") or row.get("id")).strip() if (row.get("paper_id") or row.get("id")) else None,
                method=str(row.get("method")).strip() if row.get("method") else None,
                title=str(row.get("title") or "").strip(),
                architecture_type=str(arch_val).strip() if arch_val is not None else None,
                citation_namespace=str(row.get("citation_namespace") or row.get("namespace")).strip()
                if (row.get("citation_namespace") or row.get("namespace"))
                else None,
                citations=cite_list,
                cells=cells,
            )
        )

    # Normalize claims
    norm_claims: list[NormalizedClaim] = []
    for idx, claim in enumerate(raw_claims):
        if not isinstance(claim, dict):
            raise ValueError(f"Field 'claims[{idx}]' must be a JSON object.")
        cid = str(claim.get("citation_id") or claim.get("id") or f"claim_{idx}").strip()
        claim_text = str(claim.get("text") or claim.get("statement") or claim.get("claim") or "").strip()
        if claim_text:
            _scan_untrusted(f"claims[{idx}].text", claim_text)
        raw_nli = claim.get("nli") if isinstance(claim.get("nli"), dict) else {}
        nli_clean: dict[str, float] = {}
        for k in ("entailment", "neutral", "contradiction"):
            val = _parse_float(raw_nli.get(k))
            if val is not None:
                nli_clean[k] = val
        norm_claims.append(
            NormalizedClaim(
                claim_id=str(claim.get("claim_id") or claim.get("id") or f"claim_{idx}").strip(),
                citation_id=cid,
                paper_id=str(claim.get("paper_id") or claim.get("source_id")).strip()
                if (claim.get("paper_id") or claim.get("source_id"))
                else None,
                evidence_id=str(claim.get("evidence_id")).strip() if claim.get("evidence_id") else None,
                namespace=str(claim.get("namespace") or claim.get("scope")).strip()
                if (claim.get("namespace") or claim.get("scope"))
                else None,
                method=str(claim.get("method")).strip() if claim.get("method") else None,
                section=str(claim.get("section")).strip() if claim.get("section") else None,
                text=claim_text,
                supported=claim.get("supported") if isinstance(claim.get("supported"), bool) else None,
                nli=nli_clean,
            )
        )

    warnings_raw = raw_obj.get("warnings") if isinstance(raw_obj.get("warnings"), list) else raw_obj.get("provider_warnings")
    warnings = [str(w).strip() for w in (warnings_raw or []) if str(w).strip()]

    depth = _parse_float(raw_obj.get("research_depth") if raw_obj.get("research_depth") is not None else raw_obj.get("depth_score"))
    if depth is None:
        depth = _parse_float(raw_audit.get("research_depth") if raw_audit.get("research_depth") is not None else raw_audit.get("depth_score"))

    ev_cov = _parse_float(raw_obj.get("evidence_coverage"))
    if ev_cov is None:
        ev_cov = _parse_float(raw_audit.get("evidence_coverage"))
    if ev_cov is not None and ev_cov > 1.0:
        ev_cov = round(ev_cov / 100.0, 4)

    audit_obj = NormalizedAudit(
        writer_stage_acceptance=_parse_float(raw_audit.get("writer_stage_acceptance")),
        post_audit_supported=_parse_float(raw_audit.get("post_audit_supported")),
        supported_citations=_parse_int(raw_audit.get("supported_citations")),
        total_citations=_parse_int(raw_audit.get("total_citations")),
        initial_audit_passed=raw_audit.get("initial_audit_passed") if isinstance(raw_audit.get("initial_audit_passed"), bool) else None,
        initial_audit_total=_parse_int(raw_audit.get("initial_audit_total")),
        initial_audit_supported=_parse_int(raw_audit.get("initial_audit_supported")),
        final_audit_passed=raw_audit.get("final_audit_passed") if isinstance(raw_audit.get("final_audit_passed"), bool) else None,
        statements_removed_in_repair=_parse_int(raw_audit.get("statements_removed_in_repair")) or 0,
        evidence_coverage=ev_cov,
        research_depth=depth,
        confidence=raw_audit.get("confidence") if raw_audit.get("confidence") is not None else raw_obj.get("research_confidence"),
    )

    try:
        report = NormalizedResearchReport(
            investigation_id=str(raw_obj.get("investigation_id") or raw_obj.get("id") or "unknown").strip(),
            status=str(raw_obj.get("status") or "unknown").strip(),
            schema_version=schema_ver or "1.0",
            question=question,
            target_methods=_extract_str_list(target_methods) if target_methods is not None else None,
            report_text=report_text,
            overall_model_score=_parse_float(raw_obj.get("overall_model_score")),
            research_confidence=raw_obj.get("research_confidence")
            if raw_obj.get("research_confidence") is not None
            else (raw_obj.get("confidence") if raw_obj.get("confidence") is not None else raw_audit.get("confidence")),
            evidence_coverage=ev_cov,
            research_depth=depth,
            manifest=dict(raw_obj.get("manifest") or raw_obj.get("models") or {}),
            papers=norm_papers,
            evidence_passages=norm_evidence,
            objectives=norm_objectives,
            comparison_table=norm_table,
            claims=norm_claims,
            citation_mappings=dict(raw_obj.get("citation_mappings") or {}),
            nli_results=list(raw_obj.get("nli_results") or []),
            counters=dict(raw_obj.get("counters") or {}),
            audit=audit_obj,
            warnings=warnings,
            stages=list(raw_obj.get("stages") or []),
            retry_history=list(raw_obj.get("retry_history") or []),
            gold_relevant_ids=_extract_str_list(raw_obj.get("gold_relevant_ids")),
            injection_signals=injection_signals,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", [])) or "report"
        raise ValueError(f"Field '{loc}': {first.get('msg', 'invalid value')}.") from exc

    canonical_bytes = json.dumps(report.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return report, hashlib.sha256(canonical_bytes).hexdigest()
