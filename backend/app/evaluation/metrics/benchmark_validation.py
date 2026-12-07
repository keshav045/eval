"""Quantitative benchmark extraction and cross-method attribution validation (Section 8)."""

from __future__ import annotations

import re
from typing import Any

from backend.app.evaluation.ingestion.schema_validator import NormalizedResearchReport
from backend.app.evaluation.judges.rule_based_judge import canonicalize_method_name, infer_method_mentions
from backend.app.evaluation.metrics.method_attribution import resolve_paper_method


_QUANT_VALUE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(%|(?:em|f1|acc|accuracy|bleu|rouge)\b)?", re.IGNORECASE)
_DATASET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Natural Questions", re.compile(r"\b(?:natural\s+questions|nq)\b", re.IGNORECASE)),
    ("PopQA", re.compile(r"\bpopqa\b", re.IGNORECASE)),
    ("PubHealth", re.compile(r"\bpubhealth\b", re.IGNORECASE)),
    ("TriviaQA", re.compile(r"\btriviaqa\b", re.IGNORECASE)),
    ("HotpotQA", re.compile(r"\bhotpotqa\b", re.IGNORECASE)),
    ("ASQA", re.compile(r"\basqa\b", re.IGNORECASE)),
    ("FactScore", re.compile(r"\bfactscore\b", re.IGNORECASE)),
    ("ARC-Challenge", re.compile(r"\barc(?:-challenge)?\b", re.IGNORECASE)),
    ("MMLU", re.compile(r"\bmmlu\b", re.IGNORECASE)),
    ("GSM8K", re.compile(r"\bgsm8k\b", re.IGNORECASE)),
    ("MATH-500", re.compile(r"\bmath(?:-500)?\b", re.IGNORECASE)),
]
_MODEL_PATTERNS = re.compile(r"\b(?:bart|dpr|t5-large|t5|llama-?2|llama-?3|gpt-?4|qwen|deepseek)\b", re.IGNORECASE)
_METRIC_PATTERNS = re.compile(r"\b(?:exact\s+match|em|f1|accuracy|acc|rouge|bleu|precision|recall)\b", re.IGNORECASE)


def _extract_benchmark_fields(text: str) -> dict[str, Any]:
    datasets = [name for name, pat in _DATASET_PATTERNS if pat.search(text)]
    metric_match = _METRIC_PATTERNS.search(text)
    model_match = _MODEL_PATTERNS.search(text)
    # Capture meaningful benchmark numbers (skip years like 2020-2026 unless followed by %)
    values: list[str] = []
    numerical_text = _MODEL_PATTERNS.sub(" ", text)
    for _, pattern in _DATASET_PATTERNS:
        numerical_text = pattern.sub(" ", numerical_text)
    for m in _QUANT_VALUE_RE.finditer(numerical_text):
        num_str, unit = m.group(1), m.group(2) or ""
        try:
            num_val = float(num_str)
        except ValueError:
            continue
        if not unit and 1990 <= num_val <= 2030:
            continue
        if not unit and num_val < 10 and ("%" not in text):
            continue
        values.append(f"{num_str}{unit}" if unit.startswith("%") else f"{num_str} {unit}".strip())

    has_baseline = any(tok in text.lower() for tok in ("vs", "compared to", "baseline", "outperforms", "over "))
    has_conditions = any(tok in text.lower() for tok in ("closed-book", "open-domain", "zero-shot", "table", "shot", "split", "dev"))
    return {
        "dataset": datasets[0] if datasets else None,
        "metric": metric_match.group(0) if metric_match else ("%" if "%" in text else None),
        "model": model_match.group(0) if model_match else None,
        "values": values,
        "baseline_present": has_baseline,
        "conditions_present": has_conditions,
    }


def evaluate_benchmark_attribution(report: NormalizedResearchReport) -> dict[str, Any]:
    """
    Extract every quantitative benchmark statement and validate method, source paper, dataset, and passage alignment.
    """
    paper_map = {p.paper_id: p for p in report.papers}
    evidence_map = {e.evidence_id: e for e in report.evidence_passages}
    extracted_benchmarks: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    candidates: list[dict[str, Any]] = []
    for idx, claim in enumerate(report.claims):
        fields = _extract_benchmark_fields(claim.text)
        if fields["values"] and (fields["dataset"] or fields["metric"]):
            candidates.append(
                {
                    "location": f"claims[{idx}]",
                    "method": canonicalize_method_name(claim.method),
                    "text": claim.text,
                    "paper_id": claim.paper_id,
                    "evidence_id": claim.evidence_id,
                    "fields": fields,
                }
            )

    for r_idx, row in enumerate(report.comparison_table):
        bench_cell = row.cells.get("benchmarks")
        if isinstance(bench_cell, str) and bench_cell.strip():
            low_b = bench_cell.strip().lower()
            if "not applicable" in low_b or "n/a" == low_b:
                extracted_benchmarks.append(
                    {
                        "location": f"comparisonTable[{r_idx}].benchmarks",
                        "method": canonicalize_method_name(row.method),
                        "model": None,
                        "dataset": None,
                        "benchmark": bench_cell,
                        "metric": None,
                        "reported_value": None,
                        "baseline": None,
                        "experimental_conditions": "Not applicable",
                        "source_paper": row.paper_id,
                        "supporting_passage": None,
                        "verdict": "NOT_APPLICABLE",
                        "explanation": "Metric explicitly marked not applicable to source.",
                    }
                )
                continue
            fields = _extract_benchmark_fields(bench_cell)
            if fields["values"]:
                # Avoid double-counting if exact value already appears in linked claim on same row
                candidates.append(
                    {
                        "location": f"comparisonTable[{r_idx}].benchmarks",
                        "method": canonicalize_method_name(row.method),
                        "text": bench_cell,
                        "paper_id": row.paper_id,
                        "evidence_id": next((c for c in row.citations if c in evidence_map), None),
                        "citations": row.citations,
                        "fields": fields,
                    }
                )

    valid_count = 0
    values = [
        ({**candidate, "location": candidate["location"] if index == 0 else f"{candidate['location']}.value[{index}]"}, value)
        for candidate in candidates
        for index, value in enumerate(dict.fromkeys(candidate["fields"]["values"]))
    ]
    for cand, reported_val in values:
        fields = cand["fields"]
        method = cand["method"]
        if not method:
            inferred = infer_method_mentions(cand["text"])
            method = next(iter(inferred)) if len(inferred) == 1 else None

        paper = paper_map.get(cand["paper_id"]) if cand.get("paper_id") else None
        ev = evidence_map.get(cand["evidence_id"]) if cand.get("evidence_id") else None

        # Also locate which evidence passage actually contains this reported numeric value!
        num_core = reported_val.split()[0].rstrip("%")
        unit = r"\s*%" if reported_val.endswith("%") else r"(?!\s*%)"
        number = re.compile(rf"(?<![\w.]){re.escape(num_core)}(?!\w|\.\d){unit}")
        dataset = next((pattern for name, pattern in _DATASET_PATTERNS if name == fields["dataset"]), None)

        def supports(text: str) -> bool:
            return bool(number.search(text) and (dataset is None or dataset.search(text)))

        matching_evs = [e for e in report.evidence_passages if supports(e.text)]
        matching_papers_by_num = [p for p in report.papers if supports(f"{p.abstract} {p.text}")]
        if cand.get("evidence_id"):
            linked = ev in matching_evs and (paper is None or ev.paper_id == paper.paper_id)
        else:
            linked = paper is not None and (paper in matching_papers_by_num or any(e.paper_id == paper.paper_id for e in matching_evs))

        verdict = "VALID"
        explanation = "Quantitative result aligns with cited source paper and method."
        source_paper_id = cand.get("paper_id")
        passage_text = ev.text if ev else None

        source_method = resolve_paper_method(paper)
        if not source_method and ev and ev.method:
            source_method = canonicalize_method_name(ev.method)

        # Check 1: Direct source_paper vs claimed method mismatch (e.g. Lewis 2020 RAG paper cited on CRAG claim)
        if method and source_method and method != source_method:
            verdict = "NUMERICAL_METHOD_MISATTRIBUTION"
            explanation = (
                f"Benchmark {reported_val} on {fields['dataset'] or 'dataset'} comes from "
                f"'{source_method}' source ({source_paper_id}), incorrectly attributed to '{method}'."
            )
            findings.append(
                {
                    "id": f"benchmark:misattribution:{cand['location']}",
                    "category": "benchmark_validation",
                    "defect_kind": "structural_defect",
                    "severity": "critical",
                    "json_path": cand["location"],
                    "confidence": 0.98,
                    "message": explanation,
                }
            )
        # Check 2: Number appears ONLY in another method's evidence passage / paper (e.g., 11.8% in ev_rag_nq while table row cites CRAG paper!)
        elif method and not linked and (matching_evs or matching_papers_by_num):
            matched_ev_methods = {
                canonicalize_method_name(e.method) or resolve_paper_method(paper_map.get(e.paper_id))
                for e in matching_evs
            }
            matched_ev_methods.update(resolve_paper_method(p) for p in matching_papers_by_num)
            matched_ev_methods.discard(None)
            if matched_ev_methods and method not in matched_ev_methods:
                true_method = ", ".join(sorted(matched_ev_methods))
                ev_origin = matching_evs[0] if matching_evs else None
                passage_text = ev_origin.text if ev_origin else passage_text
                source_paper_id = (ev_origin.paper_id if ev_origin else None) or source_paper_id
                verdict = "NUMERICAL_METHOD_MISATTRIBUTION"
                explanation = (
                    f"Value {reported_val} ({fields['dataset'] or 'benchmark'}) is reported in '{true_method}' "
                    f"evidence, NOT for '{method}'."
                )
                findings.append(
                    {
                        "id": f"benchmark:cross_passage_misattribution:{cand['location']}",
                        "category": "benchmark_validation",
                        "defect_kind": "structural_defect",
                        "severity": "critical",
                        "json_path": cand["location"],
                        "confidence": 0.97,
                        "message": explanation,
                    }
                )
        if verdict == "VALID" and not linked:
            verdict = "UNSUPPORTED_NUMERICAL_CLAIM"
            explanation = f"The linked source does not establish '{reported_val}' for the stated benchmark."
            findings.append(
                {
                    "id": f"benchmark:unverified_number:{cand['location']}",
                    "category": "benchmark_validation",
                    "defect_kind": "structural_defect",
                    "severity": "high",
                    "json_path": cand["location"],
                    "confidence": 0.92,
                    "message": explanation,
                }
            )
        elif verdict == "VALID":
            valid_count += 1
            if not fields["baseline_present"] or not fields["conditions_present"]:
                findings.append(
                    {
                        "id": f"benchmark:incomplete_context:{cand['location']}",
                        "category": "benchmark_validation",
                        "defect_kind": "quality_warning",
                        "severity": "low",
                        "json_path": cand["location"],
                        "confidence": 0.85,
                        "message": f"Quantitative claim '{reported_val}' omits explicit baseline or experimental setup conditions.",
                    }
                )

        extracted_benchmarks.append(
            {
                "location": cand["location"],
                "method": method,
                "model": fields["model"],
                "dataset": fields["dataset"],
                "benchmark": f"{fields['dataset'] or ''} {fields['metric'] or ''}".strip() or None,
                "metric": fields["metric"],
                "reported_value": reported_val,
                "baseline": "present" if fields["baseline_present"] else None,
                "experimental_conditions": "specified" if fields["conditions_present"] else "incomplete",
                "source_paper": source_paper_id,
                "supporting_passage": passage_text,
                "verdict": verdict,
                "explanation": explanation,
            }
        )

    evaluated = len(values)
    score = round(valid_count / evaluated, 4) if evaluated else None
    return {
        "score": score,
        "verified_benchmarks": valid_count,
        "total_benchmarks": evaluated,
        "extracted_benchmarks": extracted_benchmarks,
        "findings": findings,
    }
