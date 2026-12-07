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


def _build_acquisition_lookup(raw_obj: dict[str, Any], debug_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = raw_obj.get("acquisition_records")
    if not isinstance(records, list):
        records = debug_obj.get("acquisition_records")
    lookup: dict[str, dict[str, Any]] = {}
    if not isinstance(records, list):
        return lookup
    for rec in records:
        if not isinstance(rec, dict):
            continue
        for key in ("paper_id", "doi", "canonical_id"):
            val = rec.get(key)
            if isinstance(val, str) and val.strip():
                lookup[val.strip().lower()] = rec
    return lookup


def _extract_raw_papers(raw_obj: dict[str, Any], nested_report: dict[str, Any] | None) -> list[Any]:
    if isinstance(raw_obj.get("papers"), list):
        return raw_obj["papers"]
    if isinstance(raw_obj.get("retrieved_papers"), list):
        return raw_obj["retrieved_papers"]

    sources_val = raw_obj.get("sources")
    if isinstance(sources_val, list):
        # In ResearchLens `st-*` exports, `sources` holds provider names (e.g. ["arXiv", "Semantic Scholar"]),
        # whereas paper objects live inside `report.references` / `report.sources_consulted`.
        if any(isinstance(item, dict) for item in sources_val):
            return sources_val
        if not all(isinstance(item, str) for item in sources_val) and not nested_report:
            return sources_val

    if isinstance(nested_report, dict):
        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for bucket in ("cited_references", "references", "sources_consulted"):
            items = nested_report.get(bucket)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                ident = str(
                    item.get("id") or item.get("paper_id") or item.get("canonical_id") or item.get("doi") or ""
                ).strip().lower()
                if ident and ident in seen_ids:
                    continue
                if ident:
                    seen_ids.add(ident)
                merged.append(item)
        return merged
    return []


def _compose_nested_report_text(nested_report: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("executiveSummary", "methodology"):
        val = nested_report.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    findings = nested_report.get("findings")
    if isinstance(findings, list):
        for sec in findings:
            if not isinstance(sec, dict):
                continue
            title = str(sec.get("sectionTitle") or "").strip()
            if title:
                parts.append(title)
            for para in sec.get("paragraphs") or []:
                if isinstance(para, dict) and isinstance(para.get("text"), str) and para["text"].strip():
                    parts.append(para["text"].strip())
    for key in ("computationalRequirements", "contradictoryEvidence", "conclusion"):
        val = nested_report.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n\n".join(parts)


def _merge_nested_evidence(debug_obj: dict[str, Any], nested_report: dict[str, Any] | None) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    sources: list[Any] = []
    if isinstance(debug_obj.get("evidence_records"), list):
        sources.extend(debug_obj["evidence_records"])
    if isinstance(nested_report, dict) and isinstance(nested_report.get("evidence_appendix"), list):
        sources.extend(nested_report["evidence_appendix"])
    for idx, item in enumerate(sources):
        if not isinstance(item, dict):
            continue
        eid = str(item.get("evidence_id") or item.get("claim_id") or item.get("id") or f"ev_{idx}").strip()
        if eid not in by_id:
            by_id[eid] = dict(item)
            order.append(eid)
        else:
            merged = dict(by_id[eid])
            for k, v in item.items():
                if v is not None and (k not in merged or merged[k] in (None, "")):
                    merged[k] = v
            by_id[eid] = merged
    return [by_id[eid] for eid in order]


def _extract_nested_claims(
    nested_report: dict[str, Any] | None,
    obj_label_by_id: dict[str, str],
) -> list[dict[str, Any]]:
    if not isinstance(nested_report, dict) or not isinstance(nested_report.get("findings"), list):
        return []
    claims: list[dict[str, Any]] = []
    for sec in nested_report["findings"]:
        if not isinstance(sec, dict):
            continue
        sec_title = str(sec.get("sectionTitle") or "").strip()
        for para in sec.get("paragraphs") or []:
            if not isinstance(para, dict):
                continue
            for cit in para.get("citations") or []:
                if not isinstance(cit, dict):
                    continue
                obj_id = str(cit.get("objective_id") or "").strip()
                label = obj_label_by_id.get(obj_id, "") or sec_title
                concise_method = None
                if label and label.lower() != "citations" and "?" not in label and len(label.split()) <= 4:
                    concise_method = label
                raw_status = str(cit.get("status") or "").strip().lower()
                supported = True if raw_status in {"verified", "supported"} else (
                    False if raw_status in {"unsupported", "rejected", "contradicted"} else None
                )
                claims.append(
                    {
                        "id": cit.get("id"),
                        "claim_id": cit.get("id") or cit.get("claim_id"),
                        "citation_id": cit.get("id"),
                        "paper_id": cit.get("paperId") or cit.get("paper_id") or cit.get("paperTitle"),
                        "evidence_id": cit.get("evidence_id"),
                        "method": cit.get("method") or concise_method,
                        "section": sec_title or None,
                        "text": cit.get("claim") or cit.get("text") or "",
                        "supported": supported,
                        "objective_id": obj_id or None,
                        "source_type": cit.get("source_type"),
                        "entailment_score_reported": _parse_float(cit.get("entailmentScore")),
                    }
                )
    return claims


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

    nested_report = raw_obj.get("report") if isinstance(raw_obj.get("report"), dict) else None
    debug_obj = raw_obj.get("debug") if isinstance(raw_obj.get("debug"), dict) else {}
    manifest_obj = dict(
        raw_obj.get("manifest")
        or debug_obj.get("manifest")
        or raw_obj.get("models")
        or {}
    )
    acq_lookup = _build_acquisition_lookup(raw_obj, debug_obj)

    question = str(
        raw_obj.get("original_question")
        or raw_obj.get("question")
        or (nested_report or {}).get("original_question")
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

    raw_papers = _extract_raw_papers(raw_obj, nested_report)

    raw_table = (
        raw_obj.get("comparisonTable")
        if isinstance(raw_obj.get("comparisonTable"), list)
        else raw_obj.get("comparison_table")
    )
    if raw_table is None and nested_report is not None:
        raw_table = (
            nested_report.get("comparisonTable")
            if isinstance(nested_report.get("comparisonTable"), list)
            else nested_report.get("comparison_table")
        )
    if raw_table is None:
        raw_table = []
    if not isinstance(raw_table, list):
        raise ValueError("Field 'comparisonTable' must be a JSON array.")
    nested_method_table = (
        nested_report.get("method_comparison")
        if isinstance(nested_report, dict) and isinstance(nested_report.get("method_comparison"), list)
        else []
    )

    raw_objectives = raw_obj.get("objectives")
    if raw_objectives is None:
        raw_objectives = (
            raw_obj.get("coverage_by_objective")
            or (nested_report or {}).get("objective_coverage")
            or debug_obj.get("coverage_by_objective")
            or (debug_obj.get("plan") if isinstance(debug_obj.get("plan"), dict) else {}).get("objectives")
            or []
        )
    if not isinstance(raw_objectives, (list, dict)):
        raise ValueError("Field 'objectives' must be a JSON array or object.")

    obj_label_by_id: dict[str, str] = {}
    if isinstance(raw_objectives, dict):
        for k, v in raw_objectives.items():
            if isinstance(v, dict):
                oid = str(v.get("objective_id") or k).strip()
                lbl = str(v.get("label") or v.get("name") or v.get("objective") or k).strip()
                obj_label_by_id[oid] = lbl
    elif isinstance(raw_objectives, list):
        for item in raw_objectives:
            if isinstance(item, dict):
                oid = str(item.get("objective_id") or item.get("id") or "").strip()
                lbl = str(item.get("label") or item.get("name") or item.get("objective") or "").strip()
                if oid and lbl:
                    obj_label_by_id[oid] = lbl

    raw_evidence = raw_obj.get("evidence_passages")
    if raw_evidence is None:
        raw_evidence = raw_obj.get("evidence") or raw_obj.get("contexts")
    if not raw_evidence and (debug_obj or nested_report):
        raw_evidence = _merge_nested_evidence(debug_obj, nested_report)
    if raw_evidence is None:
        raw_evidence = []

    raw_claims = raw_obj.get("claims")
    if not isinstance(raw_claims, list):
        raw_claims = raw_obj.get("statements") if isinstance(raw_obj.get("statements"), list) else raw_obj.get("citations")
    if raw_claims is None and nested_report is not None:
        raw_claims = _extract_nested_claims(nested_report, obj_label_by_id)
    if raw_claims is None:
        raw_claims = []
    if not isinstance(raw_claims, list):
        raise ValueError("Field 'claims' (or 'citations') must be a JSON array.")

    raw_audit = raw_obj.get("audit")
    if raw_audit is None:
        nested_audit = (
            raw_obj.get("audit_results")
            or (nested_report or {}).get("audit_snapshot")
            or debug_obj.get("post_audit")
        )
        raw_audit = nested_audit if isinstance(nested_audit, dict) else {}
    if not isinstance(raw_audit, dict):
        raise ValueError("Field 'audit' must be a JSON object.")

    if isinstance(raw_obj.get("report_text"), str) and raw_obj["report_text"].strip():
        report_text = raw_obj["report_text"].strip()
    elif isinstance(raw_obj.get("answer"), str) and raw_obj["answer"].strip():
        report_text = raw_obj["answer"].strip()
    elif isinstance(nested_report, dict):
        report_text = _compose_nested_report_text(nested_report)
    else:
        report_text = str(
            raw_obj.get("report")
            or raw_obj.get("summary")
            or raw_obj.get("findings")
            or ""
        ).strip()

    if not any([raw_papers, raw_table, nested_method_table, raw_objectives, raw_claims, raw_audit, raw_evidence, report_text]):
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

    # Normalize papers and build canonical ID / title alias map
    norm_papers: list[NormalizedPaper] = []
    paper_aliases: dict[str, str] = {}
    for idx, p in enumerate(raw_papers):
        if not isinstance(p, dict):
            raise ValueError(f"Field 'papers[{idx}]' must be a JSON object.")
        pid = str(p.get("paper_id") or p.get("source_id") or p.get("id") or f"paper_{idx}").strip()
        canonical_id = str(
            p.get("canonical_id") or p.get("arxiv_id") or p.get("doi") or p.get("pmid") or ""
        ).strip() or None
        doi_val = str(p.get("doi")).strip() if p.get("doi") else None
        arxiv_val = str(p.get("arxiv_id")).strip() if p.get("arxiv_id") else None
        title = str(p.get("title") or "").strip()
        abstract = str(p.get("abstract") or "").strip()
        body = str(p.get("text") or "").strip()
        _scan_untrusted(f"papers[{idx}]", f"{title} {abstract} {body}")

        acq = (
            acq_lookup.get(pid.lower())
            or (acq_lookup.get(canonical_id.lower()) if canonical_id else None)
            or (acq_lookup.get(doi_val.lower()) if doi_val else None)
        )
        raw_pdf_status = str(p.get("pdf_status") or "unknown").strip().lower()
        if isinstance(acq, dict):
            if acq.get("error_code"):
                raw_pdf_status = str(acq["error_code"]).strip().lower()
            elif acq.get("status"):
                raw_pdf_status = str(acq["status"]).strip().lower()
        elif p.get("is_abstract_only") is True and raw_pdf_status in {"unknown", "failed", "unavailable"}:
            raw_pdf_status = "abstract_only"

        src_type = str(p.get("source_type") or "").strip().lower()
        if not src_type:
            src_type = "secondary" if p.get("is_background") is True else "unknown"

        year_val = _parse_int(p.get("year") if p.get("year") is not None else p.get("publicationYear"))
        norm_papers.append(
            NormalizedPaper(
                paper_id=pid,
                canonical_id=canonical_id,
                doi=doi_val,
                arxiv_id=arxiv_val,
                pmid=p.get("pmid"),
                title=title,
                authors=_extract_str_list(p.get("authors")),
                year=year_val,
                source_type=src_type,
                method_focus=str(p.get("method_focus")).strip() if p.get("method_focus") else None,
                pdf_status=raw_pdf_status,
                relevance_score=_parse_float(p.get("relevance_score")),
                is_relevant_gold=p.get("is_relevant_gold") if isinstance(p.get("is_relevant_gold"), bool) else None,
                abstract=abstract,
                text=body,
            )
        )
        for alias in (pid, canonical_id, doi_val, arxiv_val, p.get("internal_id"), p.get("source_id"), title):
            if isinstance(alias, str) and alias.strip():
                paper_aliases[alias.strip().lower()] = pid

    def _resolve_paper_ref(ref: Any) -> str | None:
        if not ref:
            return None
        key = str(ref).strip()
        if not key:
            return None
        return paper_aliases.get(key.lower(), key)

    # Normalize evidence passages
    norm_evidence: list[NormalizedEvidence] = []
    ev_paper_by_id: dict[str, str] = {}
    if isinstance(raw_evidence, dict):
        for eid, val in raw_evidence.items():
            txt = str((val.get("text") or val.get("exact_quote") or val.get("quote") or "") if isinstance(val, dict) else val).strip()
            if txt:
                _scan_untrusted(f"evidence.{eid}", txt)
            resolved_pid = _resolve_paper_ref((val.get("paper_id") or val.get("source_id")) if isinstance(val, dict) else None)
            if resolved_pid:
                ev_paper_by_id[str(eid)] = resolved_pid
            norm_evidence.append(
                NormalizedEvidence(
                    evidence_id=str(eid),
                    paper_id=resolved_pid,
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
            eid = str(item.get("evidence_id") or item.get("claim_id") or item.get("id") or f"ev_{idx}").strip()
            txt = str(
                item.get("text") or item.get("exact_quote") or item.get("quote") or item.get("claim_text") or item.get("passage") or ""
            ).strip()
            if txt:
                _scan_untrusted(f"evidence_passages[{idx}]", txt)
            resolved_pid = _resolve_paper_ref(item.get("paper_id") or item.get("source_id") or item.get("paper_title"))
            if resolved_pid:
                ev_paper_by_id[eid] = resolved_pid
            obj_id = str(item.get("objective_id") or "").strip()
            inferred_method = item.get("method")
            if not inferred_method and obj_id in obj_label_by_id:
                lbl = obj_label_by_id[obj_id]
                if lbl.lower() != "citations" and "?" not in lbl and len(lbl.split()) <= 4:
                    inferred_method = lbl
            extra_ev: dict[str, Any] = {}
            for extra_k in ("metric_name", "value", "unit", "dataset", "model", "baseline", "nli_label", "entailment_score", "numerical_check", "objective_id"):
                if item.get(extra_k) is not None:
                    extra_ev[extra_k] = item.get(extra_k)
            norm_evidence.append(
                NormalizedEvidence(
                    evidence_id=eid,
                    paper_id=resolved_pid,
                    method=inferred_method,
                    text=txt,
                    section=item.get("section") or item.get("page_or_source"),
                    relevance_label=item.get("is_relevant_gold") if isinstance(item.get("is_relevant_gold"), bool) else None,
                    **extra_ev,
                )
            )

    # Normalize objectives
    norm_objectives: list[NormalizedObjective] = []
    if isinstance(raw_objectives, dict):
        for name, val in raw_objectives.items():
            if isinstance(val, dict):
                obj_name = str(val.get("label") or val.get("name") or val.get("objective") or name).strip()
                status_val = str(val.get("status") or "MISSING").strip().upper()
                notes_val = str(val.get("gap_reason") or val.get("notes") or "").strip()
                ev_ids = _extract_str_list(val.get("evidence_ids"))
            else:
                obj_name = str(name).strip()
                status_val = str(val or "MISSING").strip().upper()
                notes_val = ""
                ev_ids = []
            norm_objectives.append(
                NormalizedObjective(name=obj_name, status=status_val, notes=notes_val, evidence_ids=ev_ids)
            )
    elif isinstance(raw_objectives, list):
        for idx, item in enumerate(raw_objectives):
            if not isinstance(item, dict):
                raise ValueError(f"Field 'objectives[{idx}]' must be a JSON object.")
            name = str(item.get("name") or item.get("objective") or item.get("label") or f"objective_{idx}").strip()
            norm_objectives.append(
                NormalizedObjective(
                    name=name,
                    status=str(item.get("status") or "MISSING").strip().upper(),
                    notes=str(item.get("gap_reason") or item.get("notes") or "").strip(),
                    evidence_ids=_extract_str_list(item.get("evidence_ids")),
                )
            )

    # Normalize comparison table (including nested method_comparison rows when present)
    norm_table: list[NormalizedTableRow] = []
    combined_raw_table = list(raw_table) + list(nested_method_table)
    for idx, row in enumerate(combined_raw_table):
        if not isinstance(row, dict):
            raise ValueError(f"Field 'comparisonTable[{idx}]' must be a JSON object.")
        is_method_row = idx >= len(raw_table)
        cites = (
            row.get("citations")
            or row.get("citation_ids")
            or row.get("citationId")
            or row.get("citation_id")
            or []
        )
        cite_list = _extract_str_list(cites) if not isinstance(cites, str) else re.findall(r"\[?(cite-[A-Za-z0-9_.-]+)\]?", cites)
        if is_method_row:
            ev_list = _extract_str_list(row.get("evidence_ids"))
            cite_list = list(dict.fromkeys([c for c in cite_list if c.lower().startswith("cite-")] + ev_list))
        elif not cite_list and isinstance(cites, str) and cites.strip():
            cite_list = [p.strip() for p in cites.split(",") if p.strip()]

        arch_val = row.get("architectureType") if row.get("architectureType") is not None else (
            row.get("architecture_type") if row.get("architecture_type") is not None else row.get("architecture")
        )
        row_title = str(row.get("title") or ("" if is_method_row else row.get("model") or "")).strip()
        row_pid = _resolve_paper_ref(row.get("paper_id") or row.get("id") or row_title)
        if not row_pid and cite_list:
            row_pid = next((ev_paper_by_id[c] for c in cite_list if c in ev_paper_by_id), None)

        cells: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, str):
                _scan_untrusted(f"comparisonTable[{idx}].{k}", v)
            cells[k] = v
        if is_method_row:
            if "benchmarks" not in cells:
                rep_res = row.get("reported_result")
                cells["benchmarks"] = (
                    rep_res
                    if isinstance(rep_res, str) and rep_res.strip() and rep_res.strip().lower() not in {"not established", "not extracted"}
                    else row.get("benchmark")
                )
        norm_table.append(
            NormalizedTableRow(
                row_index=idx,
                paper_id=row_pid,
                method=str(row.get("method")).strip() if row.get("method") else None,
                title=row_title,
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
        resolved_claim_pid = _resolve_paper_ref(claim.get("paper_id") or claim.get("source_id") or claim.get("paperId"))
        ev_ref = str(claim.get("evidence_id")).strip() if claim.get("evidence_id") else None
        if not resolved_claim_pid and ev_ref and ev_ref in ev_paper_by_id:
            resolved_claim_pid = ev_paper_by_id[ev_ref]
        norm_claims.append(
            NormalizedClaim(
                claim_id=str(claim.get("claim_id") or claim.get("id") or f"claim_{idx}").strip(),
                citation_id=cid,
                paper_id=resolved_claim_pid,
                evidence_id=ev_ref,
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

    warnings: list[str] = []
    for w_bucket in (
        raw_obj.get("warnings"),
        raw_obj.get("provider_warnings"),
        raw_obj.get("retrieval_warnings"),
        (nested_report or {}).get("retrieval_warnings"),
        debug_obj.get("retrieval_errors"),
        [raw_obj.get("failure_reason")] if raw_obj.get("failure_reason") else None,
    ):
        if isinstance(w_bucket, list):
            for w in w_bucket:
                txt = str(w or "").strip()
                if txt and txt not in warnings:
                    warnings.append(txt)

    depth = _parse_float(raw_obj.get("research_depth") if raw_obj.get("research_depth") is not None else raw_obj.get("depth_score"))
    if depth is None:
        depth = _parse_float(raw_audit.get("research_depth") if raw_audit.get("research_depth") is not None else raw_audit.get("depth_score"))

    ev_cov = _parse_float(raw_obj.get("evidence_coverage"))
    if ev_cov is None:
        ev_cov = _parse_float(raw_audit.get("evidence_coverage"))
    if ev_cov is not None and ev_cov > 1.0:
        ev_cov = round(ev_cov / 100.0, 4)

    stages_raw = raw_obj.get("stages") if isinstance(raw_obj.get("stages"), list) else raw_obj.get("stage_stats")
    if not stages_raw and isinstance(manifest_obj.get("stage_durations_ms"), dict):
        stages_raw = [{"name": k, "duration_ms": v} for k, v in manifest_obj["stage_durations_ms"].items()]
    stages_list = list(stages_raw or [])

    retry_list = list(raw_obj.get("retry_history") or debug_obj.get("retry_history") or [])

    counters_merged: dict[str, Any] = {}
    for src_dict in (raw_obj.get("diagnostic_counters"), raw_obj.get("counters"), debug_obj.get("diagnostic_counters")):
        if isinstance(src_dict, dict):
            counters_merged.update(src_dict)

    prov_tel = debug_obj.get("provider_telemetry")
    if isinstance(prov_tel, dict) and prov_tel:
        counters_merged["provider_telemetry"] = prov_tel
        if "retrieval_requests" not in counters_merged:
            tot_req = sum(int(v.get("requests", 0)) for v in prov_tel.values() if isinstance(v, dict))
            tot_rl = sum(int(v.get("rate_limited", 0)) for v in prov_tel.values() if isinstance(v, dict))
            if tot_req > 0:
                counters_merged["retrieval_requests"] = tot_req
                counters_merged["rate_limited_requests"] = tot_rl
        ss = prov_tel.get("Semantic Scholar")
        if isinstance(ss, dict):
            counters_merged.setdefault("semantic_scholar_requests", int(ss.get("requests", 0)))
            counters_merged.setdefault("semantic_scholar_rate_limited", int(ss.get("rate_limited", 0)))

    if retry_list and "retrieval_retries" not in counters_merged:
        counters_merged["retrieval_retries"] = len(retry_list)
        first_before = _parse_int(retry_list[0].get("verified_before_retry")) if isinstance(retry_list[0], dict) else None
        final_verified = _parse_int(raw_obj.get("verified_claims") or raw_obj.get("verifiedClaims"))
        if first_before is not None and final_verified is not None:
            counters_merged.setdefault("verified_claims_before_retries", first_before)
            counters_merged.setdefault("verified_claims_after_retries", final_verified)

    if isinstance(debug_obj.get("plan"), dict):
        counters_merged["planner"] = debug_obj["plan"]
    if isinstance(debug_obj.get("removed_sentences"), list):
        counters_merged["removed_sentences"] = debug_obj["removed_sentences"]
    if manifest_obj.get("total_elapsed_ms") is not None:
        counters_merged.setdefault("total_elapsed_ms", manifest_obj["total_elapsed_ms"])
    if isinstance(raw_obj.get("sources"), list) and all(isinstance(x, str) for x in raw_obj["sources"]):
        counters_merged["source_providers"] = list(raw_obj["sources"])

    writer_acc = _parse_float(raw_audit.get("writer_stage_acceptance"))
    if writer_acc is None and isinstance(raw_obj.get("failure_reason"), str):
        m_acc = re.search(r"accepted\s+(\d+(?:\.\d+)?)\s*%", raw_obj["failure_reason"], re.IGNORECASE)
        if m_acc:
            writer_acc = round(float(m_acc.group(1)) / 100.0, 4)

    initial_passed = raw_audit.get("initial_audit_passed") if isinstance(raw_audit.get("initial_audit_passed"), bool) else None
    if initial_passed is None and stages_list:
        for st in stages_list:
            if isinstance(st, dict) and str(st.get("name") or "") == "post_generation_audit_1" and st.get("error"):
                initial_passed = False
                break

    removed_in_repair = _parse_int(raw_audit.get("statements_removed_in_repair"))
    if removed_in_repair is None:
        if isinstance(debug_obj.get("repair_actions"), list) and debug_obj["repair_actions"]:
            removed_in_repair = len(debug_obj["repair_actions"])
        elif isinstance(debug_obj.get("removed_sentences"), list) and debug_obj["removed_sentences"]:
            removed_in_repair = len(debug_obj["removed_sentences"])
        else:
            removed_in_repair = 0

    post_sup = _parse_float(
        raw_audit.get("post_audit_supported") if raw_audit.get("post_audit_supported") is not None else raw_audit.get("integrity_ratio")
    )
    sup_cites = _parse_int(
        raw_audit.get("supported_citations") if raw_audit.get("supported_citations") is not None else raw_audit.get("supported_claims_count")
    )
    tot_cites = _parse_int(
        raw_audit.get("total_citations") if raw_audit.get("total_citations") is not None else raw_audit.get("audited_claims_count")
    )
    final_passed = (
        raw_audit.get("final_audit_passed")
        if isinstance(raw_audit.get("final_audit_passed"), bool)
        else (raw_audit.get("passed") if isinstance(raw_audit.get("passed"), bool) else None)
    )

    audit_obj = NormalizedAudit(
        writer_stage_acceptance=writer_acc,
        post_audit_supported=post_sup,
        supported_citations=sup_cites,
        total_citations=tot_cites,
        initial_audit_passed=initial_passed,
        initial_audit_total=_parse_int(raw_audit.get("initial_audit_total")),
        initial_audit_supported=_parse_int(raw_audit.get("initial_audit_supported")),
        final_audit_passed=final_passed,
        statements_removed_in_repair=removed_in_repair,
        evidence_coverage=ev_cov,
        research_depth=depth,
        confidence=raw_audit.get("confidence") if raw_audit.get("confidence") is not None else raw_obj.get("research_confidence"),
    )

    nli_res_raw = raw_obj.get("nli_results")
    if nli_res_raw is None and isinstance(debug_obj.get("removed_sentences"), list):
        nli_res_raw = debug_obj["removed_sentences"]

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
            manifest=manifest_obj,
            papers=norm_papers,
            evidence_passages=norm_evidence,
            objectives=norm_objectives,
            comparison_table=norm_table,
            claims=norm_claims,
            citation_mappings=dict(raw_obj.get("citation_mappings") or {}),
            nli_results=list(nli_res_raw or []),
            counters=counters_merged,
            audit=audit_obj,
            warnings=warnings,
            stages=stages_list,
            retry_history=retry_list,
            gold_relevant_ids=_extract_str_list(raw_obj.get("gold_relevant_ids")),
            injection_signals=injection_signals,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", [])) or "report"
        raise ValueError(f"Field '{loc}': {first.get('msg', 'invalid value')}.") from exc

    canonical_bytes = json.dumps(report.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return report, hashlib.sha256(canonical_bytes).hexdigest()
