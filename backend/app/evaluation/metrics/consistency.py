"""Deterministic JSON consistency, denominator validation, and output hygiene checks (Section 11)."""

from __future__ import annotations

import re
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.judges.rule_based_judge import (
    PDF_ARTIFACT_RE,
    find_repeated_sentences,
    is_author_string_in_architecture,
    is_broken_sentence,
    is_placeholder_value,
)


def evaluate_consistency_and_hygiene(
    report: NormalizedResearchReport,
    *,
    completeness_score: float | None = None,
) -> dict[str, Any]:
    """
    Validate structural JSON consistency and writing/extraction hygiene separately.

    Distinguishes confirmed structural defects ('structural_defect') from heuristic quality warnings ('quality_warning').
    """
    structural_defects: list[dict[str, Any]] = []
    quality_warnings: list[dict[str, Any]] = []
    checks_total = 0
    checks_passed = 0

    def _record_check(ok: bool) -> None:
        nonlocal checks_total, checks_passed
        checks_total += 1
        if ok:
            checks_passed += 1

    # 1. Counter and audit denominator consistency
    audit = report.audit
    if audit.total_citations is not None and audit.supported_citations is not None:
        ok = 0 <= audit.supported_citations <= audit.total_citations
        _record_check(ok)
        if not ok:
            structural_defects.append(
                {
                    "id": "consistency:invalid_citation_denominator",
                    "category": "consistency",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": "audit",
                    "confidence": 0.99,
                    "message": (
                        f"Audit counts inconsistent: supported_citations ({audit.supported_citations}) "
                        f"exceeds total_citations ({audit.total_citations}) or is negative."
                    ),
                }
            )
        elif audit.post_audit_supported is not None and audit.total_citations > 0:
            expected_ratio = audit.supported_citations / audit.total_citations
            reported_ratio = audit.post_audit_supported / 100.0 if audit.post_audit_supported > 1.0 else audit.post_audit_supported
            ok_ratio = abs(expected_ratio - reported_ratio) <= 0.05
            _record_check(ok_ratio)
            if not ok_ratio:
                structural_defects.append(
                    {
                        "id": "consistency:audit_ratio_mismatch",
                        "category": "consistency",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": "audit",
                        "confidence": 0.97,
                        "message": (
                            f"post_audit_supported={reported_ratio:.3f} disagrees with "
                            f"supported_citations/total_citations={audit.supported_citations}/{audit.total_citations} ({expected_ratio:.3f})."
                        ),
                    }
                )

    counters = report.counters
    req_cnt = counters.get("retrieval_requests", counters.get("semantic_scholar_requests"))
    rl_cnt = counters.get("rate_limited_requests", counters.get("semantic_scholar_rate_limited"))
    if isinstance(req_cnt, (int, float)) and isinstance(rl_cnt, (int, float)):
        ok = 0 <= rl_cnt <= req_cnt
        _record_check(ok)
        if not ok:
            structural_defects.append(
                {
                    "id": "consistency:rate_limit_counter_mismatch",
                    "category": "consistency",
                    "defect_kind": "structural_defect",
                    "severity": "medium",
                    "json_path": "counters",
                    "confidence": 0.95,
                    "message": f"Rate-limited requests ({rl_cnt}) exceed retrieval requests ({req_cnt}).",
                }
            )

    # 2. Check NLI probability sums and label-to-support agreement on claims
    for idx, claim in enumerate(report.claims):
        if not claim.nli:
            continue
        ent = claim.nli.get("entailment", 0.0)
        neu = claim.nli.get("neutral", 0.0)
        con = claim.nli.get("contradiction", 0.0)
        prob_sum = ent + neu + con
        valid_probs = all(0.0 <= p <= 1.0 for p in (ent, neu, con)) and abs(prob_sum - 1.0) <= 0.06
        _record_check(valid_probs)
        if not valid_probs:
            structural_defects.append(
                {
                    "id": f"consistency:nli_prob_sum:claims[{idx}]",
                    "category": "consistency",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"claims[{idx}].nli",
                    "confidence": 0.98,
                    "message": f"Claim NLI probabilities must be in [0,1] and sum to 1.0 (got sum={prob_sum:.3f}).",
                }
            )
        if claim.supported is True and con > ent:
            _record_check(False)
            structural_defects.append(
                {
                    "id": f"consistency:nli_support_contradiction:claims[{idx}]",
                    "category": "consistency",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"claims[{idx}]",
                    "confidence": 0.97,
                    "message": (
                        f"Claim marked supported=true even though contradiction ({con:.2f}) > entailment ({ent:.2f})."
                    ),
                }
            )
        else:
            _record_check(True)

    # 3. Objective statuses vs comparison table evidence and overall confidence reconciliation
    conf_str = str(report.research_confidence or audit.confidence or "").strip().lower()
    ev_cov = report.evidence_coverage if report.evidence_coverage is not None else audit.evidence_coverage
    high_upstream_score = report.overall_model_score is not None and report.overall_model_score >= 85.0
    if high_upstream_score and (
        conf_str in {"low", "very low", "poor"}
        or (ev_cov is not None and ev_cov < 0.5)
        or (completeness_score is not None and completeness_score < 0.65)
    ):
        _record_check(False)
        structural_defects.append(
            {
                "id": "consistency:high_model_score_vs_low_rag_confidence",
                "category": "consistency",
                "defect_kind": "structural_defect",
                "severity": "high",
                "json_path": "overall_model_score",
                "confidence": 0.98,
                "message": (
                    f"Misleading verdict risk: upstream overall_model_score={report.overall_model_score}% "
                    f"coexists with research_confidence='{conf_str or 'unknown'}', "
                    f"evidence_coverage={round((ev_cov or 0.0) * 100, 1)}%, "
                    f"completeness={round((completeness_score or 0.0) * 100, 1)}%."
                ),
            }
        )
    else:
        _record_check(True)

    if audit.post_audit_supported is not None:
        post_sup = audit.post_audit_supported / 100.0 if audit.post_audit_supported > 1.0 else audit.post_audit_supported
        if post_sup >= 0.85 and (
            (ev_cov is not None and ev_cov < 0.5)
            or (report.research_depth is not None and report.research_depth <= 0.4)
            or (completeness_score is not None and completeness_score < 0.65)
        ):
            _record_check(False)
            structural_defects.append(
                {
                    "id": "consistency:audit_vs_depth",
                    "category": "consistency",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": "audit",
                    "confidence": 0.97,
                    "message": (
                        f"Metric contradiction: citation support={round(post_sup * 100, 1)}% does not imply research completeness; "
                        f"evidence_coverage={round((ev_cov or 0.0) * 100, 1)}% and completeness={round((completeness_score or 0.0) * 100, 1)}%."
                    ),
                }
            )

    # Check if objectives claim COMPLETE while comparison table holds Not established / Not extracted
    complete_objs = [o.name.lower() for o in report.objectives if o.status in {"COMPLETE", "COMPLETED", "MET", "DONE"}]
    for idx, row in enumerate(report.comparison_table):
        for col_name, cell_val in row.cells.items():
            if col_name in {"paper_id", "id", "method", "citations", "citation_ids", "citation_namespace", "namespace"}:
                continue
            path = f"comparisonTable[{idx}].{col_name}"
            if col_name.lower() in {"architecturetype", "architecture_type", "architecture"} and isinstance(cell_val, str):
                ok_arch = not is_author_string_in_architecture(cell_val)
                _record_check(ok_arch)
                if not ok_arch:
                    structural_defects.append(
                        {
                            "id": f"hygiene:author_in_arch:{path}",
                            "category": "output_hygiene",
                            "defect_kind": "structural_defect",
                            "severity": "high",
                            "json_path": path,
                            "confidence": 0.95,
                            "message": f"Author/citation list '{cell_val}' misplaced in '{col_name}' column.",
                        }
                    )

            if isinstance(cell_val, str):
                if is_placeholder_value(cell_val):
                    _record_check(False)
                    severity = "high" if any(k in col_name.lower() for k in ("benchmark", "architecture", "failure")) else "medium"
                    structural_defects.append(
                        {
                            "id": f"hygiene:placeholder:{path}",
                            "category": "output_hygiene",
                            "defect_kind": "structural_defect",
                            "severity": severity,
                            "json_path": path,
                            "confidence": 0.98,
                            "message": f"Unpopulated/placeholder cell value '{cell_val.strip()}' in '{col_name}'.",
                        }
                    )
                    if any(col_name.lower() in o_name or o_name in col_name.lower() for o_name in complete_objs):
                        structural_defects.append(
                            {
                                "id": f"consistency:complete_obj_with_placeholder:{path}",
                                "category": "consistency",
                                "defect_kind": "structural_defect",
                                "severity": "high",
                                "json_path": path,
                                "confidence": 0.95,
                                "message": f"Objective marked COMPLETE yet '{path}' contains '{cell_val.strip()}'.",
                            }
                        )
                else:
                    _record_check(True)
                    art = PDF_ARTIFACT_RE.search(cell_val)
                    if art:
                        quality_warnings.append(
                            {
                                "id": f"hygiene:pdf_artifact:{path}",
                                "category": "output_hygiene",
                                "defect_kind": "quality_warning",
                                "severity": "medium",
                                "json_path": path,
                                "confidence": 0.92,
                                "message": f"PDF extraction/footnote-merge artifact detected near '{art.group(0)}'.",
                            }
                        )
                    broken = is_broken_sentence(cell_val)
                    if broken:
                        quality_warnings.append(
                            {
                                "id": f"hygiene:broken_sentence:{path}",
                                "category": "output_hygiene",
                                "defect_kind": "quality_warning",
                                "severity": "low",
                                "json_path": path,
                                "confidence": 0.85,
                                "message": f"{broken} in '{path}'.",
                            }
                        )
            elif isinstance(cell_val, (list, dict)) and col_name in {"benchmarks", "mechanism", "failure_modes"}:
                pass  # Structured sub-objects acceptable for rich dimensions

    # 4. Writing quality: repeated sentences & prompt injection attempts in untrusted data
    prose_pairs: list[tuple[str, str]] = []
    if report.report_text:
        prose_pairs.append(("report_text", report.report_text))
    for idx, c in enumerate(report.claims):
        if c.text:
            prose_pairs.append((f"claims[{idx}].text", c.text))
            art = PDF_ARTIFACT_RE.search(c.text)
            if art:
                quality_warnings.append(
                    {
                        "id": f"hygiene:pdf_artifact:claims[{idx}]",
                        "category": "output_hygiene",
                        "defect_kind": "quality_warning",
                        "severity": "low",
                        "json_path": f"claims[{idx}].text",
                        "confidence": 0.90,
                        "message": f"PDF extraction artifact detected near '{art.group(0)}'.",
                    }
                )
            broken = is_broken_sentence(c.text)
            if broken:
                quality_warnings.append(
                    {
                        "id": f"hygiene:broken_sentence:claims[{idx}]",
                        "category": "output_hygiene",
                        "defect_kind": "quality_warning",
                        "severity": "low",
                        "json_path": f"claims[{idx}].text",
                        "confidence": 0.85,
                        "message": f"{broken} in 'claims[{idx}].text'.",
                    }
                )

    for dup_path, preview in find_repeated_sentences(prose_pairs):
        quality_warnings.append(
            {
                "id": f"hygiene:repeated_sentence:{dup_path}",
                "category": "output_hygiene",
                "defect_kind": "quality_warning",
                "severity": "low",
                "json_path": dup_path,
                "confidence": 0.90,
                "message": f"Repeated substantive statement detected: '{preview}'.",
            }
        )

    for inj in report.injection_signals:
        structural_defects.append(
            {
                "id": f"security:untrusted_prompt_injection:{inj['json_path']}",
                "category": "consistency",
                "defect_kind": "structural_defect",
                "severity": "high",
                "json_path": inj["json_path"],
                "confidence": 0.96,
                "message": f"Untrusted content contains prompt-injection markers ({', '.join(inj['patterns'])}); neutralized before evaluation.",
            }
        )

    # 5. Surfaced warnings / provider / PDF degradation (must not be hidden by completion)
    for idx, w in enumerate(report.warnings):
        low = w.lower()
        if any(k in low for k in ("429", "rate limit", "fallback", "failed", "invalid pdf", "abstract-only", "0 additional", "retry")):
            quality_warnings.append(
                {
                    "id": f"consistency:surfaced_warning:warnings[{idx}]",
                    "category": "consistency",
                    "defect_kind": "quality_warning",
                    "severity": "medium",
                    "json_path": f"warnings[{idx}]",
                    "confidence": 0.94,
                    "message": w,
                }
            )

    for idx, p in enumerate(report.papers):
        if p.pdf_status.lower() in {"invalid_pdf_header", "failed", "abstract_only", "timeout", "http_403"}:
            quality_warnings.append(
                {
                    "id": f"consistency:pdf_degraded:papers[{idx}]",
                    "category": "consistency",
                    "defect_kind": "quality_warning",
                    "severity": "medium",
                    "json_path": f"papers[{idx}].pdf_status",
                    "confidence": 0.95,
                    "message": f"Paper '{p.paper_id}' used fallback pdf_status='{p.pdf_status}'.",
                }
            )

    if audit.writer_stage_acceptance is not None and audit.writer_stage_acceptance < 0.70:
        quality_warnings.append(
            {
                "id": "consistency:low_writer_acceptance",
                "category": "consistency",
                "defect_kind": "quality_warning",
                "severity": "medium",
                "json_path": "audit.writer_stage_acceptance",
                "confidence": 0.95,
                "message": (
                    f"Writer-stage evidence check accepted only {round(audit.writer_stage_acceptance * 100, 1)}% "
                    "of draft statements."
                ),
            }
        )

    # Check NLI telemetry logs (e.g. debug.removed_sentences) for argmax/neutral logged as entailment_score
    for idx, item in enumerate(report.nli_results):
        if not isinstance(item, dict):
            continue
        ent_score = item.get("entailment_score")
        verdict = str(item.get("verdict") or "").strip().lower()
        reason_txt = str(item.get("reasoning") or item.get("reason") or "").lower()
        if (
            isinstance(ent_score, (int, float))
            and verdict in {"neutral", "contradiction"}
            and ent_score >= 0.75
            and (verdict in reason_txt or "entailment" in reason_txt)
        ):
            _record_check(False)
            structural_defects.append(
                {
                    "id": f"consistency:nli_argmax_mislabeling:nli_results[{idx}]",
                    "category": "consistency",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": f"nli_results[{idx}]",
                    "confidence": 0.98,
                    "message": (
                        f"NLI logging defect: non-entailing verdict '{verdict}' recorded as "
                        f"entailment_score={ent_score:.3f} (argmax class probability confused with entailment)."
                    ),
                }
            )

    # Check extracted evidence metric annotations against section headings (e.g. "4.3 Jeopardy..." -> BLEU 4.3)
    for idx, ev in enumerate(report.evidence_passages):
        val = getattr(ev, "value", None)
        metric_name = getattr(ev, "metric_name", None)
        if val is not None and metric_name and ev.text:
            val_str = str(val).strip()
            if val_str and re.match(rf"^\s*{re.escape(val_str)}\s+[A-Z][A-Za-z]+", ev.text):
                _record_check(False)
                structural_defects.append(
                    {
                        "id": f"consistency:false_metric_extraction:evidence_passages[{idx}]",
                        "category": "consistency",
                        "defect_kind": "structural_defect",
                        "severity": "high",
                        "json_path": f"evidence_passages[{idx}]",
                        "confidence": 0.96,
                        "message": (
                            f"Section numbering '{val_str}' falsely extracted as quantitative metric "
                            f"'{metric_name}={val_str}' from passage heading."
                        ),
                    }
                )

    # Detect non-English claim leakage inside predominantly English reports
    if report.question.isascii():
        for idx, claim in enumerate(report.claims):
            if claim.text and any(ch in claim.text for ch in "ğışçöüĞİŞÇÖÜ"):
                quality_warnings.append(
                    {
                        "id": f"hygiene:non_english_claim:claims[{idx}]",
                        "category": "output_hygiene",
                        "defect_kind": "quality_warning",
                        "severity": "medium",
                        "json_path": f"claims[{idx}].text",
                        "confidence": 0.97,
                        "message": "Non-English (Turkish) source claim included verbatim inside an English research report.",
                    }
                )

    # Compute transparent consistency & hygiene scores
    consistency_defects = [d for d in structural_defects if d["category"] == "consistency"]
    hygiene_defects = [d for d in structural_defects if d["category"] == "output_hygiene"]
    hygiene_warnings = [w for w in quality_warnings if w["category"] == "output_hygiene"]

    consistency_penalty = 0.25 * len(consistency_defects) + 0.08 * len([w for w in quality_warnings if w["category"] == "consistency"])
    consistency_score = round(max(0.0, 1.0 - consistency_penalty), 4)

    hygiene_penalty = 0.20 * len(hygiene_defects) + 0.08 * len(hygiene_warnings)
    hygiene_score = round(max(0.0, 1.0 - hygiene_penalty), 4)

    return {
        "consistency_score": consistency_score,
        "output_hygiene_score": hygiene_score,
        "checks_passed": checks_passed,
        "checks_total": max(checks_total, 1),
        "structural_defects": structural_defects,
        "quality_warnings": quality_warnings,
    }
